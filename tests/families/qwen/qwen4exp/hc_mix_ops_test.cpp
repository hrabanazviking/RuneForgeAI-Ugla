// Q4-012 fork adaptation of upstream hc_mix_ops_test.cpp @ 3a21d3c3.
// Candidate under test: the ported family library qwen4exp_kernels'
// HcMixQ8Fused<G> at both known geometries, launched through
// qwen4exp_test_ops' OpsForHidden (DefaultOps<G>) -- upstream verbatim.
// Reference legs: upstream grades against qwen4exp_engine's rocm
// kernels + the qwen4exp_mmq C API, neither of which exists in the
// fork yet (engine Q4-023, mmq Q4-017). The fork's Flash-Next model
// carries the same-lineage in-model originals of exactly those
// functions with identical signatures, so the reference calls below
// bind to gufo::models::qwen38_flash_next::rocm (namespace ref) and
// the qfn_mmq_* C API. The candidate and every comparison are
// upstream's; only the reference binding differs.
// Deferred with the engine slices that own those kernels: upstream's
// CheckFusedProjection / CheckFusedInjectPartials / CheckBatchedReadyQ8
// and main()'s epilogue/F16-combine legs grade qwen4exp_engine kernels
// (DenseF16Gemm, HcMixF16Gemm, HcCombineF16, HcMixEpilogueVec4F16),
// not this library; they land with Q4-023/Q4-025, whose roadmap gate
// is the in-engine hc_mix oracle. The fused decode mixer legs -- the
// legs that grade THIS library -- are complete below.
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace ref = gufo::models::qwen38_flash_next::rocm;
namespace {

constexpr std::uint32_t kStreams = 4;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }

  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  HipBuffer(HipBuffer&&) = delete;
  HipBuffer& operator=(HipBuffer&&) = delete;

  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = scale *
            static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  return values;
}

void Upload(HipBuffer<float>* destination, const std::vector<float>& source) {
  CheckHip(hipMemcpy(destination->get(), source.data(), destination->bytes(),
                     hipMemcpyHostToDevice),
           "upload");
}

std::vector<float> Download(HipBuffer<float>* source, std::size_t count) {
  std::vector<float> values(count);
  CheckHip(hipMemcpy(values.data(), source->get(), source->bytes(),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

std::vector<std::uint8_t> MakeQ8_0(std::size_t blocks, std::uint32_t seed) {
  std::vector<std::uint8_t> weights(blocks * 34);
  for (std::size_t block = 0; block < blocks; ++block) {
    const __half scale = __float2half_rn(
        static_cast<float>(1 + NextRandom(&seed) % 13) / 2048.0F);
    std::memcpy(weights.data() + block * 34, &scale, sizeof(scale));
    for (std::size_t j = 0; j < 32; ++j) {
      weights[block * 34 + 2 + j] = static_cast<std::uint8_t>(
          static_cast<int>(NextRandom(&seed) % 255) - 127);
    }
  }
  return weights;
}

template<typename T>
std::vector<std::uint8_t> Bytes(HipBuffer<T>* buffer) {
  std::vector<std::uint8_t> bytes(buffer->bytes());
  CheckHip(hipMemcpy(bytes.data(), buffer->get(), bytes.size(),
                     hipMemcpyDeviceToHost),
           "download bytes");
  return bytes;
}

// Compare the one-launch decode mixer with the scalar or batch sequence,
// including small unsaturated activations and every active representation,
// across repeated launches and graph replays (the counters reset).
enum class MixerReference { Scalar, Batch };

// With `with_moe`, the fused launch also runs the MoE epilogue that writes
// block_out (reference: MoeEpilogue, then the mixer reading it).
// Flash-Next's 2560 x rank 320 by default; Qwen4-35B-A3B's is 2048 x 256.
// Each launches through its own geometry's default operator table.
template<std::uint32_t kHidden = 2560, std::uint32_t kRank = 320>
void CheckFusedDecodeMixer(std::uint32_t tokens, bool with_inject,
                           float input_scale = 1.0F,
                           MixerReference reference = MixerReference::Scalar,
                           bool with_moe = false) {
  constexpr std::size_t kDim = std::size_t{kStreams} * kHidden;
  constexpr float kEps = 1e-6F;
  const std::uint32_t parts = ref::HcInjectParts(kHidden);
  const std::uint32_t lo_cols =
      static_cast<std::uint32_t>(qfn_mmq_q8_1_bytes(1, kRank) / 36 * 32);
  const std::size_t rows = std::size_t{tokens} * kDim;
  const std::size_t mixed_count = std::size_t{tokens} * kHidden;
  const std::size_t inject_count = std::size_t{tokens} * kStreams * parts;
  const auto down = MakeQ8_0(kRank * kDim / 32, 0x5EED0001U + tokens);
  const auto up = MakeQ8_0(kDim * kRank / 32, 0x5EED0002U + tokens);
  const auto res = MakeValues(rows, 0x0123ABCDU + tokens, input_scale);
  const auto block_out =
      MakeValues(mixed_count, 0x0BADF00DU + tokens, 0.25F * input_scale);
  const auto inject = MakeValues(inject_count, 0xC0FFEE00U + tokens, 0.05F);
  auto gamma = MakeValues(kDim, 0x6A6A6A6AU, 0.25F);
  for (float& g : gamma) {
    g += 1.0F;
  }
  const auto inject_w = MakeValues(kStreams * kDim, 0x1F1F1F1FU, 0.02F);

  HipBuffer<std::uint8_t> d_down(down.size()), d_up(up.size());
  CheckHip(
      hipMemcpy(d_down.get(), down.data(), down.size(), hipMemcpyHostToDevice),
      "down weights");
  CheckHip(hipMemcpy(d_up.get(), up.data(), up.size(), hipMemcpyHostToDevice),
           "up weights");
  HipBuffer<float> d_block_out(mixed_count), d_inject(inject_count);
  HipBuffer<float> d_gamma(kDim), d_inject_w(kStreams * kDim);
  Upload(&d_block_out, block_out);
  // The MoE epilogue's operands: ten slot rows per token, their weights, the
  // shared expert's rows and its gate logit, one of 513 router columns.
  constexpr std::uint32_t kSlots = 10;
  constexpr std::uint32_t kGateStride = 513;
  const std::size_t slot_count = mixed_count * kSlots;
  HipBuffer<float> d_moe_rows(slot_count),
      d_moe_w(std::size_t{tokens} * kSlots);
  HipBuffer<float> d_moe_shared(mixed_count);
  HipBuffer<float> d_moe_gate(std::size_t{tokens} * kGateStride);
  HipBuffer<float> d_moe_out(mixed_count);
  if (with_moe) {
    Upload(&d_moe_rows,
           MakeValues(slot_count, 0x0E0E0000U + tokens, 0.5F * input_scale));
    auto w =
        MakeValues(std::size_t{tokens} * kSlots, 0x0E0E1000U + tokens, 0.05F);
    for (float& v : w)
      v += 0.1F;
    Upload(&d_moe_w, w);
    Upload(&d_moe_shared,
           MakeValues(mixed_count, 0x0E0E2000U + tokens, 0.25F * input_scale));
    Upload(&d_moe_gate, MakeValues(std::size_t{tokens} * kGateStride,
                                   0x0E0E3000U + tokens, 2.0F));
    ref::MoeEpilogue(d_moe_rows.get(), d_moe_w.get(), d_moe_shared.get(),
                   d_moe_gate.get() + kGateStride - 1, kGateStride,
                   d_block_out.get(), tokens, kSlots, kHidden, nullptr);
    CheckHip(hipDeviceSynchronize(), "MoE epilogue reference");
  }
  Upload(&d_inject, inject);
  Upload(&d_gamma, gamma);
  Upload(&d_inject_w, inject_w);
  HipBuffer<std::uint8_t> d_state(
      q::testing::OpsForHidden(kHidden).hc_mix_q8_fused_state_bytes());
  CheckHip(hipMemset(d_state.get(), 0, d_state.bytes()), "clear state");
  HipBuffer<float> d_gate(rows);

  struct Outputs {
    explicit Outputs(std::uint32_t n, std::uint32_t lo_cols)
        : res(std::size_t{n} * kDim),
          xn(std::size_t{n} * kDim),
          xn_q8(qfn_mmq_q8_1_bytes(static_cast<int>(n), kDim)),
          lo(std::size_t{n} * kRank),
          lo_q8(qfn_mmq_q8_1_bytes(static_cast<int>(n), lo_cols)),
          mixed(std::size_t{n} * kHidden),
          mixed_q8(qfn_mmq_q8_1_bytes(static_cast<int>(n), kHidden)),
          inject(std::size_t{n} * kStreams * ref::HcInjectParts(kHidden)) {}
    HipBuffer<float> res, xn;
    HipBuffer<std::uint8_t> xn_q8;
    HipBuffer<float> lo;
    HipBuffer<std::uint8_t> lo_q8;
    HipBuffer<float> mixed;
    HipBuffer<std::uint8_t> mixed_q8;
    HipBuffer<float> inject;
  };
  // Poisons every output (a skipped write cannot match) and reloads res.
  const auto reset = [&](Outputs* o, unsigned char poison) {
    CheckHip(hipMemset(o->xn.get(), poison, o->xn.bytes()), "poison");
    CheckHip(hipMemset(o->xn_q8.get(), poison, o->xn_q8.bytes()), "poison");
    CheckHip(hipMemset(o->lo.get(), poison, o->lo.bytes()), "poison");
    CheckHip(hipMemset(o->lo_q8.get(), poison, o->lo_q8.bytes()), "poison");
    CheckHip(hipMemset(o->mixed.get(), poison, o->mixed.bytes()), "poison");
    CheckHip(hipMemset(o->mixed_q8.get(), poison, o->mixed_q8.bytes()),
             "poison");
    CheckHip(hipMemset(o->inject.get(), poison, o->inject.bytes()), "poison");
    Upload(&o->res, res);
    if (with_moe)
      CheckHip(hipMemset(d_moe_out.get(), poison, d_moe_out.bytes()), "poison");
  };
  const float* w_inject = with_inject ? d_inject_w.get() : nullptr;
  Outputs ref(tokens, lo_cols), out(tokens, lo_cols);
  reset(&ref, 0x5A);
  if (reference == MixerReference::Batch) {
    // Current production CombineBatch/HcMixBatch reference, not the scalar
    // HcCombineQ8_1/SiluScaleQ8_1 sequence used by the original fused test.
    ref::HcCombine(ref.res.get(), d_block_out.get(), d_inject.get(), parts,
                 d_gamma.get(), ref.xn.get(), tokens, kHidden, kStreams, kEps,
                 nullptr, true);
    if (qfn_mmq_quantize_q8_1(ref.xn.get(), ref.xn_q8.get(), tokens, kDim,
                                   nullptr) != 0 ||
        qfn_mmq_q8_0_dense_vec_preq(
            d_down.get(), nullptr, ref.xn_q8.get(), ref.lo.get(), kRank,
            static_cast<int>(tokens), kDim, nullptr) != 0)
      throw std::runtime_error("batch down reference rejected");
    ref::SiluScale(ref.lo.get(), 1.0F / kStreams, std::size_t{tokens} * kRank,
                 nullptr);
    if (qfn_mmq_quantize_q8_1(ref.lo.get(), ref.lo_q8.get(), tokens, kRank,
                                   nullptr) != 0 ||
        qfn_mmq_q8_0_dense_vec_preq(
            d_up.get(), nullptr, ref.lo_q8.get(), d_gate.get(), kDim,
            static_cast<int>(tokens), kRank, nullptr) != 0)
      throw std::runtime_error("batch up reference rejected");
    ref::HcMixEpilogue(ref.xn.get(), d_gate.get(), w_inject, ref.mixed.get(),
                     with_inject ? ref.inject.get() : nullptr, tokens, kHidden,
                     kStreams, nullptr);
    if (qfn_mmq_quantize_q8_1(ref.mixed.get(), ref.mixed_q8.get(), tokens,
                                   kHidden, nullptr) != 0)
      throw std::runtime_error(
          "batch consumer quantization reference rejected");
  } else {
    if (!ref::HcCombineQ8_1(ref.res.get(), d_block_out.get(), d_inject.get(),
                          parts, d_gamma.get(), ref.xn.get(), ref.xn_q8.get(),
                          tokens, kHidden, kStreams, kEps, nullptr) ||
        qfn_mmq_q8_0_dense_vec_preq(
            d_down.get(), nullptr, ref.xn_q8.get(), ref.lo.get(), kRank,
            static_cast<int>(tokens), kDim, nullptr) != 0 ||
        !ref::SiluScaleQ8_1(ref.lo.get(), 1.0F / kStreams, tokens, kRank, lo_cols,
                          ref.lo_q8.get(), nullptr) ||
        qfn_mmq_q8_0_dense_vec_preq(
            d_up.get(), nullptr, ref.lo_q8.get(), d_gate.get(), kDim,
            static_cast<int>(tokens), kRank, nullptr) != 0) {
      throw std::runtime_error("decode mixer reference rejected");
    }
    ref::HcMixEpilogue(ref.xn.get(), d_gate.get(), w_inject, ref.mixed.get(),
                     with_inject ? ref.inject.get() : nullptr, tokens, kHidden,
                     kStreams, nullptr, ref.mixed_q8.get());
  }
  CheckHip(hipDeviceSynchronize(), "decode mixer reference");

  const q::HcFusedMix mix{d_down.get(),
                          d_up.get(),
                          out.res.get(),
                          d_block_out.get(),
                          d_inject.get(),
                          parts,
                          d_gamma.get(),
                          out.xn.get(),
                          out.xn_q8.get(),
                          out.lo.get(),
                          out.lo_q8.get(),
                          lo_cols,
                          w_inject,
                          out.mixed.get(),
                          out.mixed_q8.get(),
                          with_inject ? out.inject.get() : nullptr,
                          kHidden,
                          kStreams,
                          kRank,
                          kEps,
                          1.0F / kStreams};
  q::HcFusedMix moe_mix = mix;
  if (with_moe) {
    moe_mix.block_out = d_moe_out.get();
    moe_mix.moe_out = d_moe_rows.get();
    moe_mix.moe_block_out = d_moe_out.get();
    moe_mix.moe_weights = d_moe_w.get();
    moe_mix.moe_shared = d_moe_shared.get();
    moe_mix.moe_gate = d_moe_gate.get() + kGateStride - 1;
    moe_mix.moe_gate_stride = kGateStride;
    moe_mix.moe_k = kSlots;
  }
  const q::HcFusedMix& launched = with_moe ? moe_mix : mix;
  const auto compare = [&](const char* when) {
    const auto check = [&](auto& a, auto& b, const char* name) {
      if (Bytes(&a) != Bytes(&b)) {
        throw std::runtime_error(std::string("fused decode mixer changed ") +
                                 name + " (" + when + ", " +
                                 std::to_string(tokens) + " tokens)");
      }
    };
    check(ref.res, out.res, "res");
    check(ref.xn, out.xn, "xn");
    check(ref.xn_q8, out.xn_q8, "xn Q8_1");
    check(ref.lo, out.lo, "lo");
    // Only each row's ten blocks are written; its padding keeps the poison.
    const auto lo_ref = Bytes(&ref.lo_q8);
    const auto lo_out = Bytes(&out.lo_q8);
    for (std::uint32_t t = 0; t < tokens; ++t) {
      const auto row = static_cast<std::ptrdiff_t>(t * lo_cols / 32 * 36);
      if (!std::equal(lo_ref.begin() + row,
                      lo_ref.begin() + row + kRank / 32 * 36,
                      lo_out.begin() + row)) {
        throw std::runtime_error(std::string("fused decode mixer changed ") +
                                 "lo Q8_1 (" + when + ", " +
                                 std::to_string(tokens) + " tokens)");
      }
    }
    check(ref.mixed, out.mixed, "mixed");
    check(ref.mixed_q8, out.mixed_q8, "mixed Q8_1");
    if (with_moe) {
      check(d_block_out, d_moe_out, "MoE epilogue block_out");
    }
    if (with_inject) {
      check(ref.inject, out.inject, "inject partials");
    }
  };
  // Eager launches, then a captured graph replayed from poisoned outputs.
  for (int launch = 0; launch < 3; ++launch) {
    reset(&out, static_cast<unsigned char>(0xA5 + launch));
    if (!q::testing::OpsForHidden(kHidden).hc_mix_q8_fused(
            d_state.get(), launched, tokens, nullptr)) {
      throw std::runtime_error("fused decode mixer rejected");
    }
    CheckHip(hipDeviceSynchronize(), "fused decode mixer");
    compare("eager");
  }
  if (with_inject) {
    // Decode reads and rewrites one inject buffer (s_.inject).
    reset(&out, 0x77);
    Upload(&out.inject, inject);
    q::HcFusedMix aliased = launched;
    aliased.inject = out.inject.get();
    if (!q::testing::OpsForHidden(kHidden).hc_mix_q8_fused(
            d_state.get(), aliased, tokens, nullptr)) {
      throw std::runtime_error("fused decode mixer rejected");
    }
    CheckHip(hipDeviceSynchronize(), "aliased fused decode mixer");
    compare("in-place inject");
  }
  hipStream_t stream = nullptr;
  CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
           "capture");
  const bool captured = q::testing::OpsForHidden(kHidden).hc_mix_q8_fused(
      d_state.get(), launched, tokens, stream);
  CheckHip(hipStreamEndCapture(stream, &graph), "capture end");
  if (!captured) {
    throw std::runtime_error("fused decode mixer capture rejected");
  }
  CheckHip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
           "instantiate");
  for (int replay = 0; replay < 3; ++replay) {
    reset(&out, static_cast<unsigned char>(0x3C + replay));
    // The poison memsets run on the legacy NULL stream, which does not
    // order with launches on this non-blocking stream; drain them before
    // replaying, the idiom the eager paths above already use.
    CheckHip(hipDeviceSynchronize(), "poison drain");
    CheckHip(hipGraphLaunch(exec, stream), "replay");
    CheckHip(hipStreamSynchronize(stream), "replay sync");
    compare("graph replay");
  }
  (void)hipGraphExecDestroy(exec);
  (void)hipGraphDestroy(graph);
  (void)hipStreamDestroy(stream);
  // Guards: the compared outputs are finite and carry real signal.
  for (auto* buffer : {&out.res, &out.xn, &out.lo, &out.mixed}) {
    const auto values = Download(buffer, buffer->bytes() / sizeof(float));
    std::size_t nonzero = 0;
    for (const float v : values) {
      if (!std::isfinite(v)) {
        throw std::runtime_error("fused decode mixer output not finite");
      }
      nonzero += v != 0.0F;
    }
    if (nonzero * 10 < values.size() * 9) {
      throw std::runtime_error("fused decode mixer output mostly zero");
    }
  }
  std::cout << "HC fused decode mixer exact at " << tokens << " tokens"
            << (with_inject ? " with" : " without") << " inject"
            << (with_moe ? " and the MoE epilogue" : "") << "\n";
}

}  // namespace

int main() {
  try {
    for (std::uint32_t n = 1; n <= 8; ++n) {
      CheckFusedDecodeMixer(n, true);
    }

    CheckFusedDecodeMixer(1, false);
    CheckFusedDecodeMixer(5, false);
    for (std::uint32_t n = 1; n <= 8; ++n)
      for (float scale : {0.0001F, 1.0F, 10000.0F})
        CheckFusedDecodeMixer(n, n % 2 == 1, scale, MixerReference::Scalar,
                              true);
    // Target-batch routing changes must also match the separately launched
    // CombineBatch/HcMixBatch arithmetic, with small unsaturated inputs.
    for (std::uint32_t n = 1; n <= 8; ++n)
      for (bool with_inject : {false, true})
        for (float scale : {0.0001F, 1.0F, 10000.0F})
          CheckFusedDecodeMixer(n, with_inject, scale, MixerReference::Batch);
    for (std::uint32_t n = 1; n <= 8; ++n) {
      CheckFusedDecodeMixer<2048, 256>(n, true);
      CheckFusedDecodeMixer<2048, 256>(n, n % 2 == 0, 10000.0F,
                                       MixerReference::Scalar, true);
      CheckFusedDecodeMixer<2048, 256>(n, true, 0.0001F, MixerReference::Batch);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
