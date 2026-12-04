// F16-081: attention path telemetry -- the path-proof gate at the
// registry level. Every wired attention dispatch records family +
// kernel + shape + fast/fallback; this test proves (1) a fast record
// and a FORCED FALLBACK record both land in the snapshot with their
// shapes named, (2) bench mode emits every record while serve mode
// samples (counters always count -- sampling thins the log, never the
// proof), and (3) off mode counts without emitting. A dispatch path
// that falls back without recording fails its family's GPU gate
// (llama_attention_telemetry_test, gemma4 attention_ops path gates);
// a registry that drops a record fails here.
#include <cstdio>

#include "src/core/hip/detail/dispatch_telemetry.hpp"

namespace {

int failures = 0;

void Check(bool ok, const char* what) {
  std::printf("%s: %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

}  // namespace

int main() {
  using namespace gufo::hip::detail;

  // Bench mode (the default): full emission, everything counted.
  ConfigureAttentionTelemetry(AttentionTelemetryMode::kFull);
  Check(CurrentAttentionTelemetryMode() == AttentionTelemetryMode::kFull,
        "bench mode is full");
  ResetAttentionTelemetry();
  RecordAttentionPath({"qwen", "decode_split_k_fp32", false, 32, 8, 256, 4096, 1});
  RecordAttentionPath({"llama", "llama_generic", true, 8, 2, 80, 128, 1});
  auto snap = SnapshotAttentionTelemetry();
  Check(snap.total == 2 && snap.fast == 1 && snap.fallback == 1,
        "fast + forced fallback both counted");
  Check(snap.emitted == 2 && snap.withheld == 0, "bench emits every record");
  Check(snap.has_last_fallback && snap.last_fallback.family == "llama" &&
            snap.last_fallback.kernel == "llama_generic" &&
            snap.last_fallback.head_dim == 80 &&
            snap.last_fallback.heads == 8 && snap.last_fallback.kv_heads == 2 &&
            snap.last_fallback.sequence_length == 128,
        "fallback record names kernel + shape");
  Check(snap.has_last && snap.last.family == "llama",
        "last record is the fallback");

  Check(snap.total == snap.emitted + snap.withheld,
        "total == emitted + withheld invariant");

  // Serve mode: sampled emission (1 of 4), counters count everything.
  ConfigureAttentionTelemetry(AttentionTelemetryMode::kSampled, 4);
  Check(CurrentAttentionTelemetryMode() == AttentionTelemetryMode::kSampled,
        "serve mode is sampled");
  ResetAttentionTelemetry();
  for (int i = 0; i < 8; ++i) {
    RecordAttentionPath({"qwen", "prefill_wmma", false, 24, 4, 256, 2048, 512});
  }
  snap = SnapshotAttentionTelemetry();
  Check(snap.total == 8 && snap.fast == 8 && snap.fallback == 0,
        "sampled mode still counts every record");
  Check(snap.emitted == 2 && snap.withheld == 6,
        "sampled mode emits 1 of 4");

  // Off mode: counts, emits nothing.
  ConfigureAttentionTelemetry(AttentionTelemetryMode::kOff);
  ResetAttentionTelemetry();
  RecordAttentionPath({"gemma4", "single_pass", true, 32, 4, 512, 8192, 1});
  snap = SnapshotAttentionTelemetry();
  Check(snap.total == 1 && snap.fallback == 1 && snap.emitted == 0 &&
            snap.withheld == 1,
        "off mode counts without emitting");
  ResetAttentionTelemetry();
  snap = SnapshotAttentionTelemetry();
  Check(snap.total == 0 && !snap.has_last && !snap.has_last_fallback,
        "reset clears counters and last records");
  return failures == 0 ? 0 : 1;
}
