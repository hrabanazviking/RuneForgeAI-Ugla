#ifndef GUFO_CLI_MEMORY_ENV_HPP_
#define GUFO_CLI_MEMORY_ENV_HPP_

// GUFO_MEMORY_* environment twins for the M4 memory-governor knobs
// (KV-01, W11 section 3.5 step 2), in the model_env.hpp style: env
// values are read into the config BEFORE CLI parsing, so precedence is
// CLI > env > compiled default. A malformed env value fails naming the
// VARIABLE (the ResolveEffectiveModelPath style) -- there is no silent
// fallback to a default for a safety knob.

#include <charconv>
#include <cstdlib>
#include <string>
#include <string_view>

#include "src/mem/memory_governor_config.hpp"

namespace gufo::cli {

namespace memory_env_detail {

inline bool ParseU64(std::string_view text, std::uint64_t* out) {
  if (text.empty()) return false;
  const char* first = text.data();
  const char* last = first + text.size();
  const auto res = std::from_chars(first, last, *out);
  return res.ec == std::errc() && res.ptr == last;
}

inline bool ParseU32(std::string_view text, std::uint32_t* out) {
  std::uint64_t v = 0;
  if (!ParseU64(text, &v) || v > 0xffffffffULL) return false;
  *out = static_cast<std::uint32_t>(v);
  return true;
}

inline bool ParseFraction(std::string_view text, double* out) {
  if (text.empty()) return false;
  const std::string s(text);
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (end != s.c_str() + s.size()) return false;
  *out = v;
  return true;
}

inline bool Fail(const char* var, const char* value, const char* form,
                 std::string* error) {
  if (error)
    *error = std::string(var) + "='" + value +
             "' is not a valid value (expected " + form +
             "); fix or unset " + var + " -- there is no silent fallback";
  return false;
}

}  // namespace memory_env_detail

/// Applies every set GUFO_MEMORY_* variable to *config. Returns false
/// (with *error naming the variable) on the first malformed value.
[[nodiscard]] inline bool ApplyMemoryEnv(mem::MemoryGovernorConfig* config,
                                         std::string* error) {
  using namespace memory_env_detail;
  auto env = [](const char* name) -> const char* {
    const char* v = std::getenv(name);
    return (v != nullptr && *v != '\0') ? v : nullptr;
  };
  if (const char* v = env("GUFO_MEMORY_BUDGET_BYTES")) {
    // A percent-of-GTT spelling ("80%") is resolved by serve.cpp,
    // which has the sysfs GTT total; this twin leaves the field for
    // that resolution instead of failing a form the flag accepts.
    const std::string_view sv(v);
    if (!sv.empty() && sv.back() == '%') {
      // serve resolves it; nothing to apply here.
    } else if (!ParseU64(v, &config->memory_budget_bytes)) {
      return Fail("GUFO_MEMORY_BUDGET_BYTES", v, "a byte count", error);
    }
  }
  if (const char* v = env("GUFO_MEMORY_KV_DTYPE_Q8_FRACTION")) {
    if (!ParseFraction(v, &config->dtype_q8_fraction))
      return Fail("GUFO_MEMORY_KV_DTYPE_Q8_FRACTION", v,
                  "a decimal fraction in (0, 1)", error);
  }
  if (const char* v = env("GUFO_MEMORY_KV_DTYPE_Q4_FRACTION")) {
    if (!ParseFraction(v, &config->dtype_q4_fraction))
      return Fail("GUFO_MEMORY_KV_DTYPE_Q4_FRACTION", v,
                  "a decimal fraction in (0, 1)", error);
  }
  if (const char* v = env("GUFO_MEMORY_KV_UNSUPPORTED_ACTION")) {
    const std::string_view s(v);
    if (s == "refuse")
      config->kv_unsupported_action = mem::KvUnsupportedAction::kRefuse;
    else if (s == "queue")
      config->kv_unsupported_action = mem::KvUnsupportedAction::kQueue;
    else
      return Fail("GUFO_MEMORY_KV_UNSUPPORTED_ACTION", v,
                  "refuse or queue", error);
  }
  if (const char* v = env("GUFO_MEMORY_KV_SHED_STEP_BYTES")) {
    if (!ParseU64(v, &config->shed_quantum_bytes))
      return Fail("GUFO_MEMORY_KV_SHED_STEP_BYTES", v, "a byte count",
                  error);
  }
  if (const char* v = env("GUFO_MEMORY_KV_SHED_REEVAL_MS")) {
    if (!ParseU32(v, &config->shed_reevaluate_ms))
      return Fail("GUFO_MEMORY_KV_SHED_REEVAL_MS", v, "milliseconds",
                  error);
  }
  if (const char* v = env("GUFO_MEMORY_TRIM_OVERAGE_FRACTION")) {
    // Exact rational spelling num/den (W10 section 5: no float 0.333...).
    const std::string_view s(v);
    const auto slash = s.find('/');
    std::uint32_t n = 0, d = 0;
    if (slash == std::string_view::npos ||
        !ParseU32(s.substr(0, slash), &n) ||
        !ParseU32(s.substr(slash + 1), &d))
      return Fail("GUFO_MEMORY_TRIM_OVERAGE_FRACTION", v,
                  "a rational num/den such as 1/3", error);
    config->trim_overage_num = n;
    config->trim_overage_den = d;
  }
  if (const char* v = env("GUFO_MEMORY_MIN_TRIM_TOKENS")) {
    if (!ParseU32(v, &config->min_trim_tokens))
      return Fail("GUFO_MEMORY_MIN_TRIM_TOKENS", v, "a token count", error);
  }
  if (const char* v = env("GUFO_MEMORY_WORKING_SET_MIN_TOKENS")) {
    if (!ParseU32(v, &config->working_set_min_tokens))
      return Fail("GUFO_MEMORY_WORKING_SET_MIN_TOKENS", v,
                  "a token count", error);
  }
  if (const char* v = env("GUFO_MEMORY_WORKING_SET_DECODE_LEAD_TOKENS")) {
    if (!ParseU32(v, &config->working_set_decode_lead_tokens))
      return Fail("GUFO_MEMORY_WORKING_SET_DECODE_LEAD_TOKENS", v,
                  "a token count", error);
  }
  return true;
}

}  // namespace gufo::cli

#endif  // GUFO_CLI_MEMORY_ENV_HPP_
