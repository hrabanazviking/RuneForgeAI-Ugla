// F16-095: the tuned chunked-prefill scheduling default. The sweep
// (tools/chunked_prefill_sweep_bench.cpp, E4B Q4_K_M, gfx1151, one
// decoding stream + one 4096-token prefill) chose 256 tokens per
// prefill pass beside decoders: decode-step latency regression
// +2.6%/+3.2% vs decode-alone, inside the slice's 5% gate, with
// prefill throughput at 2478 tok/s (512: 2597, 128: 1779). This test
// pins the wired default and the two-dial invariant: beside decoders
// the scheduler pass (256) is the binding chunk, below the engine's
// alone-prefill forward width (ModelOptions::prefill_chunk, 2048), so
// a serve step beside decoders is one 256-row pass.
#include "engine.hpp"
#include "scheduling_profile.hpp"

#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;

namespace {

void CheckTunedDefault() {
  const auto wide = g4::GemmaSchedulingProfile(131072);
  Require(wide.pass_tokens == 256,
          "F16-095 tuned pass tokens beside decoders");
  // The clamp keeps a short context loadable (host rejects zero fields).
  const auto narrow = g4::GemmaSchedulingProfile(128);
  Require(narrow.pass_tokens == 128, "pass tokens clamp to the context");
  Require(narrow.max_layer_groups >= 1 && narrow.max_yield_decode_width >= 1,
          "no zero field at any context");
  // Two-dial invariant: the pass beside decoders never exceeds the
  // engine forward width, so one pass is one forward.
  const g4::ModelOptions options;
  Require(wide.pass_tokens <= options.prefill_chunk,
          "scheduler pass must not exceed the engine prefill chunk");
}

}  // namespace

int main() { return gemma4_test::Run(CheckTunedDefault); }
