#ifndef GUFO_CORE_HIP_DETAIL_DISPATCH_TELEMETRY_HPP_
#define GUFO_CORE_HIP_DETAIL_DISPATCH_TELEMETRY_HPP_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>

namespace gufo::hip::detail {

[[nodiscard]] inline bool DispatchTelemetryEnabled() noexcept {
  static const bool enabled = [] {
    const char* value = std::getenv("GUFO_DISPATCH_TELEMETRY");
    if (value == nullptr) {
      return false;
    }
    const std::string_view text{value};
    return text != "0" && text != "false" && text != "OFF" && text != "off";
  }();
  return enabled;
}

inline std::mutex& DispatchTelemetryOutputMutex() {
  static std::mutex mutex;
  return mutex;
}

inline void WriteTelemetryField(std::ostringstream& output,
                                std::string_view name, std::string_view value) {
  output << ",\"" << name << "\":\"";
  for (const char character : value) {
    if (character == '"' || character == '\\') {
      output << '\\';
    }
    output << character;
  }
  output << '"';
}

template<typename Writer>
inline void EmitDispatchTelemetry(std::string_view event, Writer&& writer) {
  if (!DispatchTelemetryEnabled()) {
    return;
  }

  std::ostringstream output;
  output << "{\"component\":\"gufo.dispatch\",\"event\":\"" << event << '"';
  writer(output);
  output << "}\n";

  const std::scoped_lock lock{DispatchTelemetryOutputMutex()};
  std::clog << output.str();
}

inline void EmitGemvDispatch(std::size_t m, std::size_t k, bool is_bf16,
                             std::string_view strategy) {
  EmitDispatchTelemetry("gemv", [&](std::ostringstream& output) {
    output << ",\"m\":" << m << ",\"k\":" << k << ",\"dataType\":\""
           << (is_bf16 ? "bf16" : "f32") << '"';
    WriteTelemetryField(output, "strategy", strategy);
  });
}

inline void EmitAttentionDispatch(std::string_view selected_backend,
                                  std::string_view rejected_fast_paths) {
  EmitDispatchTelemetry("attention", [&](std::ostringstream& output) {
    WriteTelemetryField(output, "selectedBackend", selected_backend);
    WriteTelemetryField(output, "rejectedFastPaths", rejected_fast_paths);
  });
}

inline void EmitHipblasLtDispatch(
    std::size_t batch_size, std::size_t m, std::size_t k, int algorithm_id,
    std::string_view solution_name, std::string_view kernel_name,
    std::string_view plan_source, std::string_view persistent_cache_status,
    std::size_t workspace_bytes, bool plan_cache_hit) {
  EmitDispatchTelemetry("hipblaslt", [&](std::ostringstream& output) {
    output << ",\"batchSize\":" << batch_size << ",\"m\":" << m
           << ",\"k\":" << k << ",\"algorithmId\":" << algorithm_id
           << ",\"workspaceBytes\":" << workspace_bytes
           << ",\"planCacheHit\":" << (plan_cache_hit ? "true" : "false");
    WriteTelemetryField(output, "solutionName", solution_name);
    WriteTelemetryField(output, "kernelName", kernel_name);
    WriteTelemetryField(output, "planSource", plan_source);
    WriteTelemetryField(output, "persistentCacheStatus",
                        persistent_cache_status);
  });
}

/// GEM-10 / REG-022: dense F16 prefill GEMM dispatch proof. The
/// below-floor leg was invisible before this emitter: production
/// silently rode the rocBLAS hipblasGemmEx fallback for every
/// sub-floor shape. Every F16 dense GEMM dispatch on the prefill
/// chunk now names the path it took (hand_wmma / hand_wmma_below_floor
/// / hipblas_rocblas) and the WMMA variant when hand-owned.
inline void EmitDenseGemmDispatch(std::size_t batch_size, std::size_t m,
                                  std::size_t k, std::string_view path,
                                  int wmma_variant) {
  EmitDispatchTelemetry("dense_gemm", [&](std::ostringstream& output) {
    output << ",\"batchSize\":" << batch_size << ",\"m\":" << m
           << ",\"k\":" << k << ",\"wmmaVariant\":" << wmma_variant;
    WriteTelemetryField(output, "path", path);
  });
}

/// GEM-09 / REG-033(b): gemma4 projection dispatch proof.
/// Executor::Project is the one dispatch point every gemma4 forward's
/// projections cross (decode, verify and prefill; dense and quantized),
/// and none of its roads emitted gufo.dispatch records -- the only
/// emitter in the extension was ExecuteDenseGemv's, on a road the F16
/// serve forwards did not exercise (F16-157 named gap 1). Every
/// Project/ProjectHalf/ProjectDraft call now names the road it took.
inline void EmitProjectionDispatch(std::size_t rows, std::size_t m,
                                   std::size_t k,
                                   std::string_view weight_type,
                                   std::string_view road) {
  EmitDispatchTelemetry("projection", [&](std::ostringstream& output) {
    output << ",\"rows\":" << rows << ",\"m\":" << m << ",\"k\":" << k;
    WriteTelemetryField(output, "weightType", weight_type);
    WriteTelemetryField(output, "road", road);
  });
}

inline void EmitGraphDispatch(std::string_view cache_status,
                              std::uint64_t requested_execution_identity = 0,
                              std::uint64_t requested_workload_identity = 0,
                              std::uint64_t stored_execution_identity = 0,
                              std::uint64_t stored_workload_identity = 0) {
  EmitDispatchTelemetry("hip_graph", [&](std::ostringstream& output) {
    WriteTelemetryField(output, "cacheStatus", cache_status);
    output << ",\"requestedExecutionIdentity\":" << requested_execution_identity
           << ",\"requestedWorkloadIdentity\":" << requested_workload_identity
           << ",\"storedExecutionIdentity\":" << stored_execution_identity
           << ",\"storedWorkloadIdentity\":" << stored_workload_identity;
  });
}

inline void EmitQwenExecutionPolicy(std::uint64_t fingerprint) {
  EmitDispatchTelemetry("qwen_policy", [&](std::ostringstream& output) {
    output << ",\"fingerprint\":" << fingerprint;
  });
}

inline void EmitQwenRouteResolution(std::string_view mode,
                                    std::uint32_t layer_index,
                                    std::string_view layer_kind,
                                    std::uint64_t route_fingerprint,
                                    std::uint32_t rejection_mask) {
  EmitDispatchTelemetry("qwen_route", [&](std::ostringstream& output) {
    WriteTelemetryField(output, "mode", mode);
    output << ",\"layerIndex\":" << layer_index;
    WriteTelemetryField(output, "layerKind", layer_kind);
    output << ",\"routeFingerprint\":" << route_fingerprint
           << ",\"rejectionMask\":" << rejection_mask;
  });
}

inline void EmitQwenGraphEligibility(std::uint64_t policy_fingerprint,
                                     std::uint64_t workload_identity,
                                     std::uint32_t rejection_mask) {
  EmitDispatchTelemetry(
      "qwen_graph_eligibility", [&](std::ostringstream& output) {
        output << ",\"policyFingerprint\":" << policy_fingerprint
               << ",\"workloadIdentity\":" << workload_identity
               << ",\"rejectionMask\":" << rejection_mask;
      });
}


// ---------------------------------------------------------------------------
// F16-081: attention path telemetry (path proof). "The fast path ran"
// must be observable, not assumed: every attention dispatch on a wired
// road records its family, kernel, shape (heads / kv_heads / head_dim /
// sequence length / rows) and whether the road taken is the fast road
// or a fallback. Records always count in the process-wide snapshot (the
// proof surface tests assert against); emission to clog follows the
// mode: full in bench (the default), sampled in serve, off only when
// GUFO_ATTENTION_TELEMETRY=off says so. A fallback that records nothing
// is a silent fallback -- the defect class this slice makes a suite
// failure (see tests/core/attention_telemetry_test.cpp and the llama /
// gemma4 path gates).
// ---------------------------------------------------------------------------

enum class AttentionTelemetryMode : std::uint8_t {
  kFull,     ///< emit every record (bench default)
  kSampled,  ///< emit 1 of N records (serve default)
  kOff,      ///< count only, emit nothing
};

struct AttentionPathRecord {
  std::string family;
  std::string kernel;
  bool fallback{false};
  std::uint32_t heads{0};
  std::uint32_t kv_heads{0};
  std::uint32_t head_dim{0};
  std::uint64_t sequence_length{0};
  std::uint64_t rows{0};
};

struct AttentionTelemetrySnapshot {
  std::uint64_t total{0};
  std::uint64_t fast{0};
  std::uint64_t fallback{0};
  std::uint64_t emitted{0};
  std::uint64_t withheld{0};  ///< records counted but not emitted
  AttentionPathRecord last{};
  AttentionPathRecord last_fallback{};
  bool has_last{false};
  bool has_last_fallback{false};
};

namespace attention_telemetry_detail {

struct State {
  std::mutex mutex;
  AttentionTelemetrySnapshot snapshot;
  AttentionTelemetryMode mode{AttentionTelemetryMode::kFull};
  std::uint64_t sample_period{64};
  bool configured{false};
};

inline State& GetState() {
  static State state;
  return state;
}

/// GUFO_ATTENTION_TELEMETRY: off | full | sample[:N]. Returns true when
/// the variable names a mode (it then overrides the caller's default).
inline bool EnvAttentionTelemetryMode(AttentionTelemetryMode& mode,
                                      std::uint64_t& period) {
  const char* value = std::getenv("GUFO_ATTENTION_TELEMETRY");
  if (value == nullptr) return false;
  const std::string_view text{value};
  if (text == "off" || text == "0") {
    mode = AttentionTelemetryMode::kOff;
    return true;
  }
  if (text == "full" || text == "on" || text == "1") {
    mode = AttentionTelemetryMode::kFull;
    return true;
  }
  if (text == "sample" || text == "sampled") {
    mode = AttentionTelemetryMode::kSampled;
    return true;
  }
  if (text.starts_with("sample:")) {
    const auto parsed = std::strtoull(std::string(text.substr(7)).c_str(),
                                      nullptr, 10);
    if (parsed >= 1) {
      mode = AttentionTelemetryMode::kSampled;
      period = parsed;
      return true;
    }
  }
  return false;
}

}  // namespace attention_telemetry_detail

/// Bench passes kFull, serve passes kSampled; the environment variable
/// wins over both. Each call re-fixes the mode (entry points call it
/// once, at startup; tests reconfigure freely).
inline void ConfigureAttentionTelemetry(AttentionTelemetryMode default_mode,
                                        std::uint64_t sample_period = 64) {
  auto& state = attention_telemetry_detail::GetState();
  const std::scoped_lock lock{state.mutex};
  state.configured = true;
  state.mode = default_mode;
  state.sample_period = sample_period == 0 ? 1 : sample_period;
  attention_telemetry_detail::EnvAttentionTelemetryMode(state.mode,
                                                        state.sample_period);
}

inline AttentionTelemetryMode CurrentAttentionTelemetryMode() {
  auto& state = attention_telemetry_detail::GetState();
  const std::scoped_lock lock{state.mutex};
  if (!state.configured) {
    // Unconfigured processes (tests, tools) behave like bench: on.
    AttentionTelemetryMode mode = AttentionTelemetryMode::kFull;
    std::uint64_t period = state.sample_period;
    if (attention_telemetry_detail::EnvAttentionTelemetryMode(mode, period)) {
      return mode;
    }
  }
  return state.mode;
}

[[nodiscard]] inline AttentionTelemetrySnapshot
SnapshotAttentionTelemetry() {
  auto& state = attention_telemetry_detail::GetState();
  const std::scoped_lock lock{state.mutex};
  return state.snapshot;
}

/// Test support: clears the counters, keeps the configured mode.
inline void ResetAttentionTelemetry() {
  auto& state = attention_telemetry_detail::GetState();
  const std::scoped_lock lock{state.mutex};
  state.snapshot = AttentionTelemetrySnapshot{};
}

inline void RecordAttentionPath(const AttentionPathRecord& record) {
  auto& state = attention_telemetry_detail::GetState();
  bool emit = false;
  {
    const std::scoped_lock lock{state.mutex};
    auto& snap = state.snapshot;
    snap.total += 1;
    if (record.fallback) {
      snap.fallback += 1;
      snap.last_fallback = record;
      snap.has_last_fallback = true;
    } else {
      snap.fast += 1;
    }
    snap.last = record;
    snap.has_last = true;
    AttentionTelemetryMode mode = state.mode;
    std::uint64_t period = state.sample_period;
    if (!state.configured) {
      attention_telemetry_detail::EnvAttentionTelemetryMode(mode, period);
    }
    switch (mode) {
      case AttentionTelemetryMode::kFull:
        emit = true;
        break;
      case AttentionTelemetryMode::kSampled:
        emit = period <= 1 || (snap.total - 1) % period == 0;
        break;
      case AttentionTelemetryMode::kOff:
        emit = false;
        break;
    }
    if (emit) {
      snap.emitted += 1;
    } else {
      snap.withheld += 1;
    }
  }
  if (!emit) return;
  std::ostringstream output;
  output << "{\"component\":\"gufo.dispatch\",\"event\":\"attention\"";
  WriteTelemetryField(output, "family", record.family);
  WriteTelemetryField(output, "kernel", record.kernel);
  WriteTelemetryField(output, "selectedBackend", record.kernel);
  WriteTelemetryField(output, "path", record.fallback ? "fallback" : "fast");
  output << ",\"heads\":" << record.heads << ",\"kvHeads\":" << record.kv_heads
         << ",\"headDim\":" << record.head_dim
         << ",\"sequenceLength\":" << record.sequence_length
         << ",\"rows\":" << record.rows << "}\n";
  const std::scoped_lock lock{DispatchTelemetryOutputMutex()};
  std::clog << output.str();
}

}  // namespace gufo::hip::detail

#endif  // GUFO_CORE_HIP_DETAIL_DISPATCH_TELEMETRY_HPP_
