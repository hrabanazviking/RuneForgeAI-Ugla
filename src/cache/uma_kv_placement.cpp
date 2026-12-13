#include "src/cache/uma_kv_placement.hpp"

#include <algorithm>

namespace gufo::cache {
namespace {
// LRU victim: smallest (step_pending class, last_used, seq). Pending-step
// sessions sort after non-pending ones in demotion/eviction class.
template <typename Map>
typename Map::iterator LruVictim(Map& m, bool hot_only) {
  auto best = m.end();
  for (auto it = m.begin(); it != m.end(); ++it) {
    if (hot_only && it->second.tier != PlacementTier::kHot) continue;
    if (best == m.end() || it->second.step_pending < best->second.step_pending ||
        (it->second.step_pending == best->second.step_pending &&
         (it->second.last_used_s < best->second.last_used_s ||
          (it->second.last_used_s == best->second.last_used_s &&
           it->second.seq < best->second.seq))))
      best = it;
  }
  return best;
}
}  // namespace

UmaKvPlacement::UmaKvPlacement(std::size_t hot, std::size_t total)
    : hot_budget_(hot), total_budget_(total) {}

void UmaKvPlacement::DemoteOne() {
  auto victim = LruVictim(entries_, true);
  if (victim == entries_.end()) return;
  victim->second.tier = PlacementTier::kCold;
  hot_charge_ -= victim->second.charge;
  ++stats_.demotions;
}

bool UmaKvPlacement::MakeHotRoom(std::size_t charge) {
  while (hot_charge_ + charge > hot_budget_) {
    const std::size_t before = hot_charge_;
    DemoteOne();
    if (hot_charge_ == before) return false;  // nothing demotable
  }
  return true;
}

AdmitResult UmaKvPlacement::Admit(double now_s, const std::string& session,
                                  std::size_t tokens, std::size_t bpt,
                                  const std::vector<std::uint8_t>& payload,
                                  bool step_pending) {
  const std::size_t charge = OccupancyCharge(tokens, bpt);
  if (charge > total_budget_) {
    ++stats_.refusals;
    return AdmitResult::kRefused;
  }
  auto existing = entries_.find(session);
  if (existing != entries_.end()) {  // re-admission refreshes in place
    if (existing->second.tier == PlacementTier::kHot)
      hot_charge_ -= existing->second.charge;
    total_charge_ -= existing->second.charge;
    entries_.erase(existing);
  }
  // Fit the total budget: demote hot sessions first, then evict cold LRU.
  while (total_charge_ + charge > total_budget_) {
    bool progressed = false;
    // Evict the coldest cold entry (demotion alone cannot free total).
    auto victim = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->second.tier != PlacementTier::kCold) continue;
      if (victim == entries_.end() ||
          it->second.last_used_s < victim->second.last_used_s ||
          (it->second.last_used_s == victim->second.last_used_s &&
           it->second.seq < victim->second.seq))
        victim = it;
    }
    if (victim != entries_.end()) {
      total_charge_ -= victim->second.charge;
      entries_.erase(victim);
      ++stats_.evictions;
      progressed = true;
    }
    if (!progressed) break;
  }
  if (total_charge_ + charge > total_budget_) {
    // Only hot entries remain and they still do not leave room: demote
    // them all to cold, then evict cold LRU until it fits.
    while (hot_charge_ > 0) DemoteOne();
    while (total_charge_ + charge > total_budget_ && !entries_.empty()) {
      auto victim = LruVictim(entries_, false);
      total_charge_ -= victim->second.charge;
      entries_.erase(victim);
      ++stats_.evictions;
    }
  }
  if (total_charge_ + charge > total_budget_) {
    ++stats_.refusals;
    return AdmitResult::kRefused;
  }
  Entry e;
  e.tokens = tokens;
  e.bytes_per_token = bpt;
  e.charge = charge;
  e.step_pending = step_pending;
  e.last_used_s = now_s;
  e.seq = next_seq_++;
  e.payload = payload;
  AdmitResult result;
  if (charge <= hot_budget_ && MakeHotRoom(charge)) {
    e.tier = PlacementTier::kHot;
    hot_charge_ += charge;
    result = AdmitResult::kAdmittedHot;
  } else {
    e.tier = PlacementTier::kCold;
    result = AdmitResult::kAdmittedCold;
  }
  total_charge_ += charge;
  entries_.emplace(session, std::move(e));
  ++stats_.admissions;
  return result;
}

PlacementAccessResult UmaKvPlacement::Access(
    double now_s, const std::string& session, std::size_t tokens,
    std::size_t bpt, const std::vector<std::uint8_t>& oracle) {
  PlacementAccessResult r;
  auto it = entries_.find(session);
  if (it == entries_.end()) {
    ++stats_.misses;
    r.ttft_ms = tokens * kPrefillMsPerToken;
    stats_.total_ttft_ms += r.ttft_ms;
    return r;
  }
  Entry& e = it->second;
  r.hit = true;
  r.payload = e.payload;
  if (e.payload != oracle) ++stats_.byte_mismatches;
  e.last_used_s = now_s;
  if (e.tier == PlacementTier::kHot) {
    ++stats_.hot_hits;
    r.ttft_ms = kHotHitTtftMs;
  } else {
    ++stats_.cold_hits;
    r.ttft_ms = PromotionMs(e.tokens, e.bytes_per_token);
    // Promote: free hot room by demoting others (never this entry: it is
    // cold right now, so DemoteOne cannot pick it). A session larger
    // than the whole hot tier stays cold and is served from cold.
    if (e.charge <= hot_budget_ && MakeHotRoom(e.charge)) {
      e.tier = PlacementTier::kHot;
      hot_charge_ += e.charge;
      r.promoted = true;
      ++stats_.promotions;
    }
  }
  stats_.total_ttft_ms += r.ttft_ms;
  (void)bpt;
  return r;
}

bool UmaKvPlacement::Contains(const std::string& s) const {
  return entries_.count(s) != 0;
}
bool UmaKvPlacement::IsHot(const std::string& s) const {
  auto it = entries_.find(s);
  return it != entries_.end() && it->second.tier == PlacementTier::kHot;
}

FlatKvPlacement::FlatKvPlacement(std::size_t total) : total_budget_(total) {}

AdmitResult FlatKvPlacement::Admit(double now_s, const std::string& session,
                                   std::size_t tokens, std::size_t bpt,
                                   const std::vector<std::uint8_t>& payload,
                                   bool step_pending) {
  (void)step_pending;
  const std::size_t charge = OccupancyCharge(tokens, bpt);
  if (charge > total_budget_) {
    ++stats_.refusals;
    return AdmitResult::kRefused;
  }
  auto existing = entries_.find(session);
  if (existing != entries_.end()) {
    total_charge_ -= existing->second.charge;
    entries_.erase(existing);
  }
  while (total_charge_ + charge > total_budget_ && !entries_.empty()) {
    auto victim = entries_.begin();
    for (auto it = entries_.begin(); it != entries_.end(); ++it)
      if (it->second.last_used_s < victim->second.last_used_s ||
          (it->second.last_used_s == victim->second.last_used_s &&
           it->second.seq < victim->second.seq))
        victim = it;
    total_charge_ -= victim->second.charge;
    entries_.erase(victim);
    ++stats_.evictions;
  }
  if (total_charge_ + charge > total_budget_) {
    ++stats_.refusals;
    return AdmitResult::kRefused;
  }
  Entry e;
  e.charge = charge;
  e.last_used_s = now_s;
  e.seq = next_seq_++;
  e.payload = payload;
  total_charge_ += charge;
  entries_.emplace(session, std::move(e));
  ++stats_.admissions;
  return AdmitResult::kAdmittedHot;
}

PlacementAccessResult FlatKvPlacement::Access(
    double now_s, const std::string& session, std::size_t tokens,
    std::size_t bpt, const std::vector<std::uint8_t>& oracle) {
  (void)bpt;
  PlacementAccessResult r;
  auto it = entries_.find(session);
  if (it == entries_.end()) {
    ++stats_.misses;
    r.ttft_ms = tokens * kPrefillMsPerToken;
    stats_.total_ttft_ms += r.ttft_ms;
    return r;
  }
  r.hit = true;
  r.payload = it->second.payload;
  if (it->second.payload != oracle) ++stats_.byte_mismatches;
  it->second.last_used_s = now_s;
  ++stats_.hot_hits;
  r.ttft_ms = kHotHitTtftMs;
  stats_.total_ttft_ms += r.ttft_ms;
  return r;
}

bool FlatKvPlacement::Contains(const std::string& s) const {
  return entries_.count(s) != 0;
}
}  // namespace gufo::cache
