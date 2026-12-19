// Q4-054 gate: speed phase gate -- profile + verdict slice, on the
// real Heretic GGUF (env GUFO_QWEN4_GGUF). No engine code change is
// shipped by this slice; the measurements, the identity legs and
// the traces are the gate. Legs:
//  * fixed set: the Q4-032 prompt reproduces its 64-token baseline
//    under every profiled model configuration (lookup on/off,
//    max_context 8192/4096).
//  * step localisation (Q4-051 follow-up): greedy decode t/s
//    (96 tokens, best of 2, Q4-051 protocol) at depths
//    1536/1792/1920/1984/2048/2112/2176/2560 with prompt-lookup ON,
//    the same measurement lookup OFF at 1024/1792/2048/2560, and a
//    context discriminator: depths 1024/2048/3072 at max_context
//    4096 vs 8192. Lookup on/off outputs must be byte-identical.
//  * 4224 seam: StepCapacity/StepThrough trace at remaining
//    4096/4224/4225/5000/6144/8064/8192 under an unbounded budget
//    (StepThrough internally calls AcquireWidePasses; a through
//    width above the 4224 narrow through-capacity proves the wide
//    pass was acquired), plus engine Sync prefill t/s at the same
//    lengths, plus split-vs-whole prefill identity at 4224/4225.
//  * Q4 leg (optional env GUFO_QWEN4_Q4_GGUF): one engine-direct
//    decode reading at depth 1024 on the Q4_K_M file when the
//    caller supplies it; no identity is gated on that file (it is
//    requantized from Q8_0, so its tokens may legitimately differ).
//  * attribution limit: the executor exposes no per-phase/kernel
//    timing hooks (grep of qwen4exp_engine headers, 2026-12-18:
//    only runner model-load chrono points exist), so no per-phase
//    attribution is reported; that limit is printed, not hidden.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

namespace {
int g_checks = 0;
void Require(bool c, const std::string& m) {
  ++g_checks;
  if (!c) throw std::runtime_error("FAIL: " + m);
}
constexpr std::uint32_t kBaseline[] = {
    11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898,
    369, 21047, 13, 561, 6511, 314, 17163, 369, 23327, 13, 561, 6511, 314,
    32208, 369, 77916, 13, 561, 6511, 314, 279, 24844, 369, 36492, 13, 561,
    6511, 314, 31868, 369, 35938, 13, 561, 6511, 314, 28169, 369, 13762, 13,
    561, 6511, 314, 33741, 369, 44745, 13, 561, 6511, 314, 23655, 369};
using Session = gufo::models::qwen4exp::Session;
std::int32_t GreedyStep(Session& s) {
  const auto row = s.Logits();
  Require(row.size() == 248320, "logits row is the full vocabulary");
  return static_cast<std::int32_t>(
      std::distance(row.begin(), std::max_element(row.begin(), row.end())));
}
std::vector<std::int32_t> Generate(Session& s, std::size_t count) {
  std::vector<std::int32_t> out;
  std::string err;
  for (std::size_t i = 0; i < count; ++i) {
    const auto token = GreedyStep(s);
    out.push_back(token);
    Require(s.Evaluate(token, &err), "evaluate: " + err);
  }
  return out;
}
double Seconds(std::chrono::steady_clock::time_point a,
               std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_GGUF unset: real-file legs skipped\n";
    std::cout << "qwen4exp_speed_phase_profile_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo::models;
    std::string err;
    auto load_model = [&](const char* p, bool prompt_lookup,
                          std::uint32_t max_context) {
      qwen4exp::ModelOptions options;
      options.traits = &qwen4_35b_a3b::Traits();
      options.ops = &qwen4exp::rocm::testing::OpsForHidden(2048);
      options.max_context = max_context;
      options.prompt_lookup = prompt_lookup;
      std::string lerr;
      auto m = qwen4exp::Model::Load(p, options, &lerr);
      Require(m != nullptr, "Model::Load: " + lerr);
      return m;
    };
    auto fresh_session = [&](qwen4exp::Model& m, std::uint32_t ctx) {
      std::string serr;
      auto s = m.CreateSession(gufo::core::SessionMode::kSpeculative, ctx, gufo::mem::KvDtype::kFp16,
                               &serr);
      if (s == nullptr)
        s = m.CreateSession(gufo::core::SessionMode::kAutoregressive, ctx, gufo::mem::KvDtype::kFp16,
                            &serr);
      Require(s != nullptr, "CreateSession: " + serr);
      return s;
    };
    auto fixed_set = [&](qwen4exp::Model& m, std::uint32_t ctx,
                         const std::string& tag) {
      const std::vector<std::int32_t> fixed = {760, 6511, 314, 9338, 369};
      auto s = fresh_session(m, ctx);
      Require(s->Sync(fixed, &err), tag + " Sync fixed prompt: " + err);
      const auto out = Generate(*s, 64);
      for (std::size_t i = 0; i < 64; ++i)
        Require(out[i] == static_cast<std::int32_t>(kBaseline[i]),
                tag + " fixed-set token " + std::to_string(i) +
                    " matches the Q4-032 baseline");
    };
    auto make_stream = [&](qwen4exp::Model& m, std::size_t n) {
      const auto unit = m.Tokenize(
          "The capital of France is Paris. The capital of Germany is "
          "Berlin. The capital of Italy is Rome. ");
      Require(!unit.empty(), "profile unit tokenizes");
      std::vector<std::int32_t> stream;
      while (stream.size() < n)
        stream.insert(stream.end(), unit.begin(), unit.end());
      stream.resize(n);
      return stream;
    };
    constexpr std::size_t kDecodeTokens = 96;
    auto decode_at = [&](qwen4exp::Model& m, std::uint32_t ctx,
                         const std::vector<std::int32_t>& stream,
                         std::size_t depth, const std::string& tag,
                         std::vector<std::int32_t>* first_out) {
      const std::span<const std::int32_t> prompt(stream.data(), depth);
      double best = 1e30;
      for (int rep = 0; rep < 2; ++rep) {
        auto s = fresh_session(m, ctx);
        Require(s->Sync(prompt, &err), tag + " Sync profile prompt: " + err);
        const auto t0 = std::chrono::steady_clock::now();
        const auto out = Generate(*s, kDecodeTokens);
        const auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, Seconds(t0, t1));
        if (rep == 0 && first_out) *first_out = out;
      }
      std::cout << tag << " depth=" << depth << " decode_seconds=" << best
                << " decode_tps=" << (kDecodeTokens / best)
                << " ms_per_token=" << (1000.0 * best / kDecodeTokens)
                << "\n";
      return kDecodeTokens / best;
    };
    std::cout << "attribution=none_exposed executor exposes no per-phase "
                 "or per-kernel timing hooks; per-phase attribution "
                 "not reported (see record)\n";
    // ---- Model A: lookup ON, max_context 8192 (serving default). ----
    auto model = load_model(path, true, 8192);
    fixed_set(*model, 8192, "ctx8192_lookup_on");
    auto stream = make_stream(*model, 8192);
    // 4224 seam: pass-width trace.
    std::cout << "pass_width planned_chunk=" << model->PlannedChunk()
              << " planned_through=" << model->PlannedThrough()
              << " prefill_capacity=" << model->PrefillCapacity()
              << " prefill_through_capacity="
              << model->PrefillThroughCapacity() << "\n";
    for (const std::size_t rem :
         {4096, 4224, 4225, 5000, 6144, 8064, 8192}) {
      const auto cap = model->StepCapacity(
          rem, std::numeric_limits<std::size_t>::max());
      const auto thr = model->StepThrough(
          rem, std::numeric_limits<std::size_t>::max());
      const bool wide = thr > model->PrefillThroughCapacity();
      std::cout << "seam remaining=" << rem << " step_capacity=" << cap
                << " step_through=" << thr
                << " wide_acquired=" << (wide ? 1 : 0) << "\n";
      Require(cap > 0 && thr >= cap - 128, "step widths are coherent");
      if (rem <= 4224)
        Require(!wide, "remaining <= 4224 stays on narrow passes");
      else
        Require(wide, "remaining > 4224 acquires the wide pass");
    }
    model->ReleaseWidePasses();
    // 4224 seam: prefill throughput at the seam lengths (best of 2).
    std::map<std::size_t, std::vector<std::int32_t>> seam_whole;
    for (const std::size_t len :
         {4096, 4224, 4225, 5000, 6144, 8064, 8192}) {
      const std::span<const std::int32_t> prompt(stream.data(), len);
      double best = 1e30;
      for (int rep = 0; rep < 2; ++rep) {
        auto s = fresh_session(*model, 8192);
        const auto t0 = std::chrono::steady_clock::now();
        Require(s->Sync(prompt, &err), "Sync seam prompt: " + err);
        const auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, Seconds(t0, t1));
        if (rep == 0 && (len == 4224 || len == 4225))
          seam_whole[len] = Generate(*s, 16);
      }
      std::cout << "seam_prefill len=" << len << " sync_seconds=" << best
                << " prefill_tps=" << (len / best) << "\n";
    }
    // Identity: split-vs-whole prefill at 4224 and 4225.
    for (const std::size_t len : {4224, 4225}) {
      const std::span<const std::int32_t> prompt(stream.data(), len);
      auto s = fresh_session(*model, 8192);
      Require(s->Sync(prompt.subspan(0, len / 2), &err),
              "Sync seam first half");
      Require(s->Sync(prompt, &err), "Sync seam extension");
      const auto split_out = Generate(*s, 16);
      Require(split_out == seam_whole[len],
              "split prefill at " + std::to_string(len) +
                  " is byte-identical to whole prefill");
    }
    // Step localisation: lookup ON fine grid around 2048.
    std::map<std::size_t, std::vector<std::int32_t>> on_out;
    for (const std::size_t depth :
         {1536, 1792, 1920, 1984, 2048, 2112, 2176, 2560}) {
      std::vector<std::int32_t> out;
      decode_at(*model, 8192, stream, depth, "decode_lookup_on", &out);
      on_out[depth] = out;
    }
    // Context discriminator at max_context 8192 (depths 1024/2048/3072).
    for (const std::size_t depth : {1024, 2048, 3072})
      decode_at(*model, 8192, stream, depth, "decode_ctx8192", nullptr);
    // ---- Model B: lookup OFF, max_context 8192. ----
    {
      auto plain = load_model(path, false, 8192);
      fixed_set(*plain, 8192, "ctx8192_lookup_off");
      for (const std::size_t depth : {1024, 1792, 2048, 2560}) {
        std::vector<std::int32_t> out;
        decode_at(*plain, 8192, stream, depth, "decode_lookup_off", &out);
        if (on_out.count(depth))
          Require(out == on_out[depth],
                  "lookup off decode byte-identical to lookup on at " +
                      std::to_string(depth));
      }
    }
    // ---- Model C: lookup ON, max_context 4096 (discriminator). ----
    {
      auto small = load_model(path, true, 4096);
      fixed_set(*small, 4096, "ctx4096_lookup_on");
      std::cout << "ctx4096 prefill_capacity=" << small->PrefillCapacity()
                << " prefill_through_capacity="
                << small->PrefillThroughCapacity() << "\n";
      auto stream4 = make_stream(*small, 3072);
      for (const std::size_t depth : {1024, 2048, 3072})
        decode_at(*small, 4096, stream4, depth, "decode_ctx4096", nullptr);
    }
    // ---- Optional Q4 leg: one reading on the Q4_K_M file. ----
    if (const char* q4 = std::getenv("GUFO_QWEN4_Q4_GGUF")) {
      auto q4model = load_model(q4, true, 8192);
      auto q4stream = make_stream(*q4model, 1024);
      decode_at(*q4model, 8192, q4stream, 1024, "decode_q4km_lookup_on",
                nullptr);
      std::cout << "q4_leg file=" << q4
                << " quant=Q4_K_M requantized_from=Q8_0 prompt_lookup=on "
                   "depth=1024 tokens=96 best_of_2\n";
    } else {
      std::cout << "q4_leg skipped: GUFO_QWEN4_Q4_GGUF unset (house Q4 "
                   "reading pending Q4-053)\n";
    }
    std::cout << "qwen4exp_speed_phase_profile_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
