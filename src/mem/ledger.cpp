#include "src/mem/ledger.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

#include "src/core/platform/os_info.hpp"

namespace gufo::mem {

namespace {

// `key` minus CmaFree, in bytes: free CMA pages count as free or available
// but hold only movable pages, never GPU memory.
std::optional<std::uint64_t> ParseMeminfo(std::string_view meminfo,
                                          std::string_view wanted) {
  std::optional<std::uint64_t> value_kib;
  std::uint64_t cma_free_kib = 0;
  std::istringstream lines{std::string(meminfo)};
  for (std::string line; std::getline(lines, line);) {
    std::istringstream fields(line);
    std::string key;
    std::uint64_t kib = 0;
    if (!(fields >> key >> kib))
      continue;
    if (key == wanted)
      value_kib = kib;
    else if (key == "CmaFree:")
      cma_free_kib = kib;
  }
  if (!value_kib)
    return std::nullopt;
  return (*value_kib > cma_free_kib ? *value_kib - cma_free_kib : 0) * 1024;
}

std::optional<std::uint64_t> ReadMeminfo(std::string_view wanted) {
  std::ifstream file("/proc/meminfo");
  if (!file)
    return std::nullopt;
  std::ostringstream text;
  text << file.rdbuf();
  return ParseMeminfo(text.str(), wanted);
}

}  // namespace

std::optional<std::uint64_t> ParseMeminfoAvailable(std::string_view meminfo) {
  return ParseMeminfo(meminfo, "MemAvailable:");
}

std::optional<std::uint64_t> ParseMeminfoFree(std::string_view meminfo) {
  return ParseMeminfo(meminfo, "MemFree:");
}

std::uint64_t HostFreeBytes() {
  if (const auto free = ReadMeminfo("MemFree:"))
    return *free;
  return HostAvailableBytes();
}

std::optional<std::uint64_t> ParseBuddyinfoPageBlocks(
    std::string_view buddyinfo) {
  // "Node 0, zone   Normal  c0 c1 ... c10": counts of free blocks by order.
  constexpr std::size_t kOrder = 9;  // 2 MiB with 4 KiB pages
  std::istringstream lines{std::string(buddyinfo)};
  std::uint64_t bytes = 0;
  bool any = false;
  for (std::string line; std::getline(lines, line);) {
    const auto zone = line.find("zone");
    if (zone == std::string::npos)
      continue;
    std::istringstream fields(line.substr(zone + 4));
    std::string name;
    fields >> name;
    std::uint64_t count = 0;
    for (std::size_t order = 0; fields >> count; ++order)
      if (order >= kOrder)
        bytes += count * (std::uint64_t{4096} << order);
    any = true;
  }
  if (!any)
    return std::nullopt;
  return bytes;
}

std::uint64_t HostFreeFloorBytes() {
  static const std::uint64_t floor =
      HostFloorBytes() + (std::uint64_t{4} << 30);
  return floor;
}

bool CanCreatePagesWithoutReclaim(std::uint64_t bytes) {
  const std::uint64_t floor = HostFreeFloorBytes();
  // Blocks to spare beyond the request: 512 MiB.
  constexpr std::uint64_t kMargin = std::uint64_t{256} * kPageBytes;
  if (HostFreeBytes() < floor + bytes)
    return false;
  std::ifstream file("/proc/buddyinfo");
  if (!file)
    return true;
  std::ostringstream text;
  text << file.rdbuf();
  const auto blocks = ParseBuddyinfoPageBlocks(text.str());
  return !blocks || *blocks >= bytes + kMargin;
}

std::uint64_t HostAvailableBytes() {
  if (const auto available = ReadMeminfo("MemAvailable:"))
    return *available;
  return platform::AvailableMemoryBytes();
}

std::uint64_t BackgroundFloorBytes(std::uint64_t total_bytes) noexcept {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
  return std::clamp<std::uint64_t>(total_bytes / 16, 4 * kGiB, 8 * kGiB);
}

std::uint64_t HostFloorBytes() {
  const auto memory = platform::QueryHostMemory();
  return BackgroundFloorBytes(memory ? memory->total_bytes : 0);
}

bool HeapCoversHost(std::uint64_t heap_total_bytes,
                    std::uint64_t host_total_bytes) noexcept {
  return host_total_bytes != 0 &&
         heap_total_bytes + BackgroundFloorBytes(host_total_bytes) >=
             host_total_bytes;
}


namespace {

std::uint64_t MonotonicNowUs() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

/// "1.17" -> 117 (hundredths of a percent). Strict: digits with an optional
/// one- or two-digit fraction, nothing else, and at most 100.00.
std::optional<std::uint32_t> ParsePsiAvgCpc(std::string_view value) {
  const auto dot = value.find('.');
  const std::string_view whole =
      dot == std::string_view::npos ? value : value.substr(0, dot);
  if (whole.empty())
    return std::nullopt;
  std::uint32_t whole_part = 0;
  for (const char c : whole) {
    if (c < '0' || c > '9')
      return std::nullopt;
    whole_part = whole_part * 10 + static_cast<std::uint32_t>(c - '0');
    if (whole_part > 100)
      return std::nullopt;
  }
  std::uint32_t fraction = 0;
  if (dot != std::string_view::npos) {
    const std::string_view digits = value.substr(dot + 1);
    if (digits.empty() || digits.size() > 2)
      return std::nullopt;
    for (const char c : digits) {
      if (c < '0' || c > '9')
        return std::nullopt;
      fraction = fraction * 10 + static_cast<std::uint32_t>(c - '0');
    }
    if (digits.size() == 1)
      fraction *= 10;
  }
  const std::uint32_t cpc = whole_part * 100 + fraction;
  if (cpc > 10000)
    return std::nullopt;
  return cpc;
}

/// Unsigned 64-bit, digits only, overflow-checked (the PSI `total=` field).
std::optional<std::uint64_t> ParsePsiTotalUs(std::string_view value) {
  if (value.empty())
    return std::nullopt;
  std::uint64_t total = 0;
  for (const char c : value) {
    if (c < '0' || c > '9')
      return std::nullopt;
    const std::uint64_t digit = static_cast<std::uint64_t>(c - '0');
    if (total > (std::numeric_limits<std::uint64_t>::max() - digit) / 10)
      return std::nullopt;
    total = total * 10 + digit;
  }
  return total;
}

struct PsiLineValues {
  std::uint32_t avg10_cpc{0};
  std::uint32_t avg60_cpc{0};
  std::uint32_t avg300_cpc{0};
  std::uint64_t total_us{0};
};

/// Parses the key=value tail of one `some`/`full` line. Every documented
/// key must be present and valid; unknown keys are ignored.
std::optional<PsiLineValues> ParsePsiLine(std::istringstream& fields) {
  std::optional<std::uint32_t> avg10, avg60, avg300;
  std::optional<std::uint64_t> total;
  for (std::string token; fields >> token;) {
    const auto eq = token.find('=');
    if (eq == std::string::npos)
      continue;
    const std::string_view key(token.data(), eq);
    const std::string_view value(token.data() + eq + 1,
                                 token.size() - eq - 1);
    if (key == "avg10")
      avg10 = ParsePsiAvgCpc(value);
    else if (key == "avg60")
      avg60 = ParsePsiAvgCpc(value);
    else if (key == "avg300")
      avg300 = ParsePsiAvgCpc(value);
    else if (key == "total")
      total = ParsePsiTotalUs(value);
  }
  if (!avg10 || !avg60 || !avg300 || !total)
    return std::nullopt;
  return PsiLineValues{*avg10, *avg60, *avg300, *total};
}

const char* PressurePath(PsiResource resource) {
  switch (resource) {
    case PsiResource::kMemory:
      return "/proc/pressure/memory";
    case PsiResource::kCpu:
      return "/proc/pressure/cpu";
    case PsiResource::kIo:
      return "/proc/pressure/io";
  }
  return "/proc/pressure/memory";
}

}  // namespace

PsiSnapshot ParsePressure(std::string_view text, PsiResource resource) {
  PsiSnapshot snapshot;
  snapshot.resource = resource;
  bool some_parsed = false;
  bool full_parsed = false;
  std::istringstream lines{std::string(text)};
  for (std::string line; std::getline(lines, line);) {
    std::istringstream fields(line);
    std::string key;
    if (!(fields >> key))
      continue;
    const bool is_some = key == "some";
    if (!is_some && key != "full")
      continue;
    if ((is_some && some_parsed) || (!is_some && full_parsed))
      continue;  // First occurrence of a line wins.
    // A malformed line invalidates only itself (W5 rule 5): its fields
    // stay zero and the other line is still used. The contract type
    // carries no per-line validity flag; availability is kOk when at
    // least one line parsed.
    const auto values = ParsePsiLine(fields);
    if (!values)
      continue;
    if (is_some) {
      some_parsed = true;
      snapshot.some_avg10_cpc = values->avg10_cpc;
      snapshot.some_avg60_cpc = values->avg60_cpc;
      snapshot.some_avg300_cpc = values->avg300_cpc;
      snapshot.some_total_us = values->total_us;
    } else {
      full_parsed = true;
      snapshot.full_avg10_cpc = values->avg10_cpc;
      snapshot.full_avg60_cpc = values->avg60_cpc;
      snapshot.full_avg300_cpc = values->avg300_cpc;
      snapshot.full_total_us = values->total_us;
    }
  }
  if (some_parsed || full_parsed)
    snapshot.availability = PsiAvailability::kOk;
  return snapshot;
}

PsiSnapshot ReadPressure(PsiResource resource) {
  PsiSnapshot snapshot;
  snapshot.resource = resource;
  snapshot.sampled_at_mono_us = MonotonicNowUs();
  std::ifstream file(PressurePath(resource));
  if (!file)
    return snapshot;
  std::ostringstream text;
  text << file.rdbuf();
  if (file.bad())
    return snapshot;
  snapshot = ParsePressure(text.str(), resource);
  snapshot.sampled_at_mono_us = MonotonicNowUs();
  return snapshot;
}

PsiSnapshot ReadPressureMemory() { return ReadPressure(PsiResource::kMemory); }

void DerivePsiRate(PsiSnapshot* current, const PsiSnapshot& previous) noexcept {
  if (current == nullptr ||
      current->availability != PsiAvailability::kOk ||
      previous.availability != PsiAvailability::kOk ||
      current->resource != previous.resource ||
      current->sampled_at_mono_us <= previous.sampled_at_mono_us)
    return;
  const std::uint64_t interval =
      current->sampled_at_mono_us - previous.sampled_at_mono_us;
  if (interval > kPsiRateMaxGapUs)
    return;
  current->interval_us = interval;
  // Stall totals are wall-clock time, so a delta beyond the interval is an
  // accounting anomaly: clamp to 100% rather than report past it (W5 4.3).
  const auto rate = [interval](std::uint64_t now_total,
                               std::uint64_t previous_total) {
    const std::uint64_t delta = now_total - previous_total;  // Wrap-safe.
    if (delta >= interval)
      return std::uint32_t{10000};
    return static_cast<std::uint32_t>(delta * 10000 / interval);
  };
  current->some_rate_cpc = rate(current->some_total_us, previous.some_total_us);
  current->full_rate_cpc = rate(current->full_total_us, previous.full_total_us);
  current->rate_valid = true;
}

}  // namespace gufo::mem
