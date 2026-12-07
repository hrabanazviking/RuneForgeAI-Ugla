#include "gtt_budget.hpp"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <system_error>

namespace gufo::models::gemma4 {
namespace {

std::optional<std::uint64_t> ReadUintFile(const std::filesystem::path& path) {
  std::ifstream in(path);
  std::uint64_t value = 0;
  if (!in || !(in >> value)) {
    return std::nullopt;
  }
  return value;
}

struct SysfsGtt {
  std::uint64_t total{0};
  std::uint64_t used{0};
};

/// Largest GTT total across DRM cards wins (the compute card on the Z13);
/// `used` is read from that same card so the pair is consistent.
std::optional<SysfsGtt> ReadSysfsGtt() {
  std::error_code ec;
  std::optional<SysfsGtt> best;
  for (const auto& entry :
       std::filesystem::directory_iterator("/sys/class/drm", ec)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) {
      continue;
    }
    const auto total = ReadUintFile(entry.path() / "device" /
                                    "mem_info_gtt_total");
    if (!total || *total == 0) {
      continue;
    }
    const auto used = ReadUintFile(entry.path() / "device" /
                                   "mem_info_gtt_used");
    if (!best || *total > best->total) {
      best = SysfsGtt{*total, used.value_or(0)};
    }
  }
  return best;
}

}  // namespace

std::optional<std::uint64_t> GttBudgetOverride() {
  const char* raw = std::getenv(kGttBudgetEnv);
  if (raw == nullptr || *raw == '\0') {
    return std::nullopt;
  }
  std::uint64_t value = 0;
  const std::string_view text(raw);
  const auto parsed =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (parsed.ec != std::errc() || parsed.ptr != text.data() + text.size() ||
      value == 0) {
    return std::nullopt;
  }
  return value;
}

std::optional<GttBudget> ReadGttBudget() {
  const auto sysfs = ReadSysfsGtt();
  if (const auto override = GttBudgetOverride()) {
    return GttBudget{*override, sysfs ? sysfs->used : 0, true};
  }
  if (sysfs) {
    return GttBudget{sysfs->total, sysfs->used, false};
  }
  return std::nullopt;
}

std::string GttGiB(std::uint64_t bytes) {
  const double gib = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.2f", gib);
  return buf;
}

std::string GttAdmissionError(const std::string& model_name,
                              const GttRequirement& req,
                              const GttBudget& budget) {
  const std::uint64_t required = req.Total();
  const std::uint64_t projected = budget.used_bytes + required;
  if (projected + kGttReserveBytes <= budget.budget_bytes) {
    return {};
  }
  return "gemma4 GTT budget exceeded for '" + model_name +
         "': admission requires " + std::to_string(required) + " B (" +
         GttGiB(required) + " GiB) = weights " +
         std::to_string(req.weights_bytes) + " B + KV cache " +
         std::to_string(req.kv_bytes) + " B + scratch " +
         std::to_string(req.scratch_bytes) + " B, plus GTT already in use " +
         std::to_string(budget.used_bytes) + " B and reserve " +
         std::to_string(kGttReserveBytes) +
         " B, against an effective GTT budget of " +
         std::to_string(budget.budget_bytes) + " B (" +
         GttGiB(budget.budget_bytes) + " GiB" +
         (budget.from_env ? ", from GUFO_GTT_BUDGET_BYTES" : "") +
         "); refusing the load before allocation instead of failing "
         "mid-load at the runtime cliff";
}

}  // namespace gufo::models::gemma4
