#ifndef GUFO_MODELS_GEMMA4_GTT_BUDGET_HPP_
#define GUFO_MODELS_GEMMA4_GTT_BUDGET_HPP_

#include <cstdint>
#include <optional>
#include <string>

namespace gufo::models::gemma4 {

/// F16-117: GTT/UMA admission budget. On gfx1151 the device allocations
/// live in GTT (system RAM carved by the amdgpu driver); the hard budget
/// is the driver's GTT size (mem_info_gtt_total, 100 GiB on the Z13),
/// NOT total RAM and NOT MemAvailable. A load whose weights + KV (at the
/// requested context) + executor scratch + reserve would push GTT use
/// past the budget fails at admission with a named, sized error instead
/// of falling off the runtime cliff (paging / OOM mid-load or mid-run).
/// Admission only: this accounting never touches inference numerics.
///
/// Budget source order: GUFO_GTT_BUDGET_BYTES env override (bytes,
/// decimal; exists for testability), else the largest
/// /sys/class/drm/card*/device/mem_info_gtt_total, else nullopt (no
/// GTT accounting available; admission is skipped, never guessed).
inline constexpr const char* kGttBudgetEnv = "GUFO_GTT_BUDGET_BYTES";
/// Headroom kept free inside the budget for the runtime and per-request
/// buffers (mirrors SnapshotMemory::kDeviceReserveBytes, 1 GiB).
inline constexpr std::uint64_t kGttReserveBytes = std::uint64_t{1} << 30;

struct GttBudget {
  std::uint64_t budget_bytes{0};  ///< Effective budget (after override).
  std::uint64_t used_bytes{0};    ///< GTT already in use at admission.
  bool from_env{false};           ///< Budget came from the env override.
};

/// Reads the effective budget + current GTT use. Nullopt when neither
/// the env override nor any DRM sysfs node yields a budget.
[[nodiscard]] std::optional<GttBudget> ReadGttBudget();

/// Parses the env override; nullopt when unset or malformed.
[[nodiscard]] std::optional<std::uint64_t> GttBudgetOverride();

struct GttRequirement {
  std::uint64_t weights_bytes{0};  ///< Bound GGUF tensor bytes (+ draft).
  std::uint64_t kv_bytes{0};       ///< One session cache at the context.
  std::uint64_t scratch_bytes{0};  ///< Executor scratch (0 pre-upload:
                                   ///< covered by the reserve; the exact
                                   ///< post-upload check passes it).
  [[nodiscard]] std::uint64_t Total() const noexcept {
    return weights_bytes + kv_bytes + scratch_bytes;
  }
};

/// Returns the named, sized admission error when `req` does not fit in
/// `budget` (used + required + reserve > budget); empty string when it
/// fits. Pure arithmetic: unit-testable without a GPU or a model.
[[nodiscard]] std::string GttAdmissionError(const std::string& model_name,
                                            const GttRequirement& req,
                                            const GttBudget& budget);

/// Human-readable GiB with 2 decimals, for error messages and logs.
[[nodiscard]] std::string GttGiB(std::uint64_t bytes);

}  // namespace gufo::models::gemma4

#endif  // GUFO_MODELS_GEMMA4_GTT_BUDGET_HPP_
