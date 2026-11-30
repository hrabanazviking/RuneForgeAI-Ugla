// SPDX-License-Identifier: MIT
// U1 audit harness (Aesir -> Gufo transplants, cross-audit Piece 03 §U1).
//
// Settles whether the vendored llama.cpp MMQ IQ vecdot code in the
// Flash-Next copy (src/models/qwen38_flash_next/kernels/rocm/mmq/
// vecdotq.hpp) computes the same dot products as the fork's CPU oracle
// (src/core/quant/ggml_dequant.cpp DequantizeRow). The DeepSeek copy's
// IQ2_XXS / IQ2_XS vec_dot functions are run over the same blocks as a
// second data point, and both copies' device grid/sign tables are
// dumped and compared byte-for-byte against each other and against the
// CPU grids in src/core/quant/ggml_iq_grids.inc.
//
// Method: real blocks are sampled from pinned GGUF artifacts (tensor
// name + flat block index recorded in the output). Each sampled block
// is dotted on the GPU by summing vec_dot_*_q8_1 over iqs = 0,2,..14
// (one call per 32-element group, the upstream MMVQ calling
// convention) with a fixed Q8_1-quantized activation row. The host
// reference dequantizes the same block with DequantizeRow and dots in
// fp64 against the dequantized form of the same Q8_1 activation, so
// the only difference under test is the vendored code's IQ-domain
// arithmetic (grid values, sign handling, scale composition).
//
// Inputs come from argv or environment:
//   --iq2-xxs=PATH --iq2-xs=PATH --iq2-s=PATH --iq3-xxs=PATH
//   GUFO_U1_IQ2_XXS_GGUF, GUFO_U1_IQ2_XS_GGUF, GUFO_U1_IQ2_S_GGUF,
//   GUFO_U1_IQ3_XXS_GGUF
// With no inputs the test prints SKIP and returns 77.

#include "qfn_mmq_prelude.h"

namespace qfn_mmq {
#include "common.hpp"
#include "vecdotq.hpp"
}  // namespace qfn_mmq

// The DeepSeek copy lives in mmq_iq_vecdot_audit_ds.hip (its own TU:
// both vendored ggml-common.h files share an include guard).
extern "C" int u1_ds_vecdot(int type, const unsigned char* h_blocks,
                            std::size_t block_bytes, const void* h_act,
                            float* h_out, int n);
extern "C" int u1_ds_tables(std::uint64_t* h_iq2xs,
                            std::uint8_t* h_ksigns);

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"

namespace core_grids {
#include "src/core/quant/ggml_iq_grids.inc"
}  // namespace core_grids

namespace {

constexpr int kBlockElems = 256;
constexpr int kGroups = 8;  // 32-element groups per 256 block

struct Q81Block {
  std::uint16_t d;
  std::uint16_t s;
  std::int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

std::uint16_t FloatToFp16(float f) {
  const __half h = __float2half(f);
  std::uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

// ggml quantize_row_q8_1 semantics: per 32 elements d = amax/127,
// qs = round(x/d). The scale is stored as fp16 exactly as the device
// will read it back, and the reference uses that same stored scale.
std::array<Q81Block, kGroups> QuantizeActivation(
    const std::array<float, kBlockElems>& x) {
  std::array<Q81Block, kGroups> out{};
  for (int g = 0; g < kGroups; ++g) {
    float amax = 0.0F;
    for (int i = 0; i < 32; ++i)
      amax = std::max(amax, std::abs(x[g * 32 + i]));
    float d = amax / 127.0F;
    if (d == 0.0F) d = 1.0F;
    const std::uint16_t d_bits = FloatToFp16(d);
    const float d_eff = gufo::quant::Fp16ToFloat(d_bits);
    Q81Block blk{};
    blk.d = d_bits;
    long sum = 0;
    for (int i = 0; i < 32; ++i) {
      long q = std::lrintf(x[g * 32 + i] / d_eff);
      q = std::max(-127L, std::min(127L, q));
      blk.qs[i] = static_cast<std::int8_t>(q);
      sum += q;
    }
    blk.s = FloatToFp16(d_eff * static_cast<float>(sum));
    out[g] = blk;
  }
  return out;
}

double ReferenceDot(gufo::core::GgmlType type, const std::uint8_t* block,
                    const std::array<Q81Block, kGroups>& act) {
  std::array<float, kBlockElems> w{};
  const bool ok = gufo::quant::DequantizeRow(type, block, w.data(),
                                             kBlockElems);
  if (!ok) {
    std::fprintf(stderr, "DequantizeRow failed\n");
    std::exit(1);
  }
  double dot = 0.0;
  for (int i = 0; i < kBlockElems; ++i) {
    const Q81Block& b = act[i / 32];
    const double a = static_cast<double>(b.qs[i % 32]) *
                     static_cast<double>(gufo::quant::Fp16ToFloat(b.d));
    dot += static_cast<double>(w[i]) * a;
  }
  return dot;
}

struct Sample {
  std::string tensor;
  std::uint64_t block_index;  // flat block index inside the tensor
  std::vector<std::uint8_t> bytes;
};

// Samples up to per_tensor blocks from up to max_tensors tensors of
// the given type, evenly spread, recording provenance.
std::vector<Sample> SampleBlocks(const char* path, gufo::core::GgmlType type,
                                 std::size_t block_bytes, int max_tensors,
                                 int per_tensor) {
  std::string err;
  auto reader = gufo::core::GgufReader::OpenFile(path, &err);
  if (!reader) {
    std::fprintf(stderr, "cannot open %s: %s\n", path, err.c_str());
    std::exit(1);
  }
  std::vector<const gufo::core::GgufTensorInfo*> tensors;
  for (const auto& t : reader->GetTensors()) {
    if (t.type != type || t.dimensions.empty()) continue;
    const std::uint64_t row = t.dimensions[0];
    if (row < kBlockElems || row % kBlockElems != 0) continue;
    tensors.push_back(&t);
  }
  if (tensors.empty()) {
    std::fprintf(stderr, "no suitable tensors of target type in %s\n", path);
    std::exit(1);
  }
  std::vector<Sample> out;
  const int pick = std::min<int>(max_tensors, static_cast<int>(tensors.size()));
  for (int ti = 0; ti < pick; ++ti) {
    const auto* t = tensors[(ti * tensors.size()) / pick];
    const std::uint64_t row = t->dimensions[0];
    std::uint64_t rows = 1;
    for (std::size_t d = 1; d < t->dimensions.size(); ++d)
      rows *= t->dimensions[d];
    const std::uint64_t total_blocks = rows * (row / kBlockElems);
    const int take =
        std::min<int>(per_tensor, static_cast<int>(total_blocks));
    const auto* base = static_cast<const std::uint8_t*>(t->data);
    for (int s = 0; s < take; ++s) {
      const std::uint64_t idx =
          (static_cast<std::uint64_t>(s) * total_blocks) / take;
      Sample sample;
      sample.tensor = std::string(t->name);
      sample.block_index = idx;
      sample.bytes.assign(base + idx * block_bytes,
                          base + (idx + 1) * block_bytes);
      out.push_back(std::move(sample));
    }
  }
  return out;
}

struct Stats {
  int n = 0;
  double max_abs = 0.0;
  double sum_abs = 0.0;
  double sum_sq = 0.0;
  double max_rel = 0.0;  // rel to |ref| floored at 1e-3 * rms(ref)
  int over_1e3 = 0;
  int over_1e2 = 0;
  double worst_ref = 0.0;
  double worst_got = 0.0;
  std::string worst_where;
};

void Accumulate(Stats& st, double ref, double got, const std::string& where,
                double ref_floor) {
  const double err = std::abs(got - ref);
  ++st.n;
  st.sum_abs += err;
  st.sum_sq += err * err;
  const double rel = err / std::max(std::abs(ref), ref_floor);
  if (err > st.max_abs) {
    st.max_abs = err;
    st.worst_ref = ref;
    st.worst_got = got;
    st.worst_where = where;
  }
  st.max_rel = std::max(st.max_rel, rel);
  if (rel > 1e-3) ++st.over_1e3;
  if (rel > 1e-2) ++st.over_1e2;
}

void PrintStats(const char* label, const Stats& st) {
  std::printf(
      "%-28s n=%4d  max_abs=%.6g  mean_abs=%.6g  rms=%.6g  max_rel=%.4g  "
      "rel>1e-3:%d  rel>1e-2:%d\n",
      label, st.n, st.max_abs, st.n ? st.sum_abs / st.n : 0.0,
      st.n ? std::sqrt(st.sum_sq / st.n) : 0.0, st.max_rel, st.over_1e3,
      st.over_1e2);
  if (st.n)
    std::printf("    worst: %s ref=%.8g got=%.8g\n", st.worst_where.c_str(),
                st.worst_ref, st.worst_got);
}

}  // namespace

__global__ void VecdotFnKernel(int type, const unsigned char* blocks,
                               const qfn_mmq::block_q8_1* act, float* out,
                               int nblocks) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  float sum = 0.0F;
  for (int iqs = 0; iqs < 16; iqs += 2) {
    switch (type) {
      case 0: sum += qfn_mmq::vec_dot_iq2_xxs_q8_1(blocks, act, b, iqs); break;
      case 1: sum += qfn_mmq::vec_dot_iq2_xs_q8_1(blocks, act, b, iqs); break;
      case 2: sum += qfn_mmq::vec_dot_iq2_s_q8_1(blocks, act, b, iqs); break;
      case 3: sum += qfn_mmq::vec_dot_iq3_xxs_q8_1(blocks, act, b, iqs); break;
    }
  }
  out[b] = sum;
}

__global__ void DumpTablesFn(std::uint64_t* iq2xs, std::uint32_t* iq3xxs,
                             std::uint64_t* iq2s, std::uint8_t* ksigns) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 512) iq2xs[i] = qfn_mmq::iq2xs_grid[i];
  if (i < 256) iq3xxs[i] = qfn_mmq::iq3xxs_grid[i];
  if (i < 1024) iq2s[i] = qfn_mmq::iq2s_grid[i];
  if (i < 128) ksigns[i] = qfn_mmq::ksigns_iq2xs[i];
}

namespace {

void CheckHip(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error at %s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

template <typename ActT, typename Kernel>
std::vector<float> RunVecdot(Kernel kernel, int type,
                             const std::vector<Sample>& samples,
                             std::size_t block_bytes,
                             const std::array<Q81Block, kGroups>& act) {
  const int n = static_cast<int>(samples.size());
  std::vector<std::uint8_t> flat;
  flat.reserve(n * block_bytes);
  for (const auto& s : samples)
    flat.insert(flat.end(), s.bytes.begin(), s.bytes.end());
  unsigned char* d_blocks = nullptr;
  ActT* d_act = nullptr;
  float* d_out = nullptr;
  CheckHip(hipMalloc(&d_blocks, flat.size()), "malloc blocks");
  CheckHip(hipMalloc(&d_act, sizeof(ActT) * kGroups), "malloc act");
  CheckHip(hipMalloc(&d_out, sizeof(float) * n), "malloc out");
  CheckHip(hipMemcpy(d_blocks, flat.data(), flat.size(),
                     hipMemcpyHostToDevice), "copy blocks");
  CheckHip(hipMemcpy(d_act, act.data(), sizeof(ActT) * kGroups,
                     hipMemcpyHostToDevice), "copy act");
  kernel<<<(n + 255) / 256, 256>>>(type, d_blocks, d_act, d_out, n);
  CheckHip(hipGetLastError(), "kernel launch");
  CheckHip(hipDeviceSynchronize(), "kernel sync");
  std::vector<float> out(n);
  CheckHip(hipMemcpy(out.data(), d_out, sizeof(float) * n,
                     hipMemcpyDeviceToHost), "copy out");
  hipFree(d_blocks);
  hipFree(d_act);
  hipFree(d_out);
  return out;
}

void CompareTables() {
  std::uint64_t* d_xs = nullptr;
  std::uint32_t* d_3x = nullptr;
  std::uint64_t* d_2s = nullptr;
  std::uint8_t* d_ks = nullptr;
  CheckHip(hipMalloc(&d_xs, sizeof(std::uint64_t) * 512), "tbl");
  CheckHip(hipMalloc(&d_3x, sizeof(std::uint32_t) * 256), "tbl");
  CheckHip(hipMalloc(&d_2s, sizeof(std::uint64_t) * 1024), "tbl");
  CheckHip(hipMalloc(&d_ks, 128), "tbl");
  DumpTablesFn<<<4, 256>>>(d_xs, d_3x, d_2s, d_ks);
  CheckHip(hipDeviceSynchronize(), "tbl sync");
  std::array<std::uint64_t, 512> fn_xs{};
  std::array<std::uint32_t, 256> fn_3x{};
  std::array<std::uint64_t, 1024> fn_2s{};
  std::array<std::uint8_t, 128> fn_ks{};
  CheckHip(hipMemcpy(fn_xs.data(), d_xs, sizeof(fn_xs), hipMemcpyDeviceToHost), "tbl copy");
  CheckHip(hipMemcpy(fn_3x.data(), d_3x, sizeof(fn_3x), hipMemcpyDeviceToHost), "tbl copy");
  CheckHip(hipMemcpy(fn_2s.data(), d_2s, sizeof(fn_2s), hipMemcpyDeviceToHost), "tbl copy");
  CheckHip(hipMemcpy(fn_ks.data(), d_ks, sizeof(fn_ks), hipMemcpyDeviceToHost), "tbl copy");
  std::array<std::uint64_t, 512> ds_xs{};
  std::array<std::uint8_t, 128> ds_ks{};
  if (u1_ds_tables(ds_xs.data(), ds_ks.data()) != 0) {
    std::fprintf(stderr, "u1_ds_tables failed\n");
    std::exit(1);
  }
  hipFree(d_xs); hipFree(d_3x); hipFree(d_2s); hipFree(d_ks);
  auto count_diff = [](const auto& a, const auto& b) {
    int diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
      if (a[i] != b[i]) ++diff;
    return diff;
  };
  std::printf("table iq2xs_grid  FN-vs-core diffs: %d/512\n", count_diff(fn_xs, core_grids::kIq2xsGrid));
  std::printf("table iq2xs_grid  DS-vs-core diffs: %d/512\n", count_diff(ds_xs, core_grids::kIq2xsGrid));
  std::printf("table iq2xs_grid  FN-vs-DS   diffs: %d/512\n", count_diff(fn_xs, ds_xs));
  std::printf("table iq3xxs_grid FN-vs-core diffs: %d/256\n", count_diff(fn_3x, core_grids::kIq3xxsGrid));
  std::printf("table iq2s_grid   FN-vs-core diffs: %d/1024\n", count_diff(fn_2s, core_grids::kIq2sGrid));
  std::printf("table ksigns      FN-vs-core diffs: %d/128\n", count_diff(fn_ks, core_grids::kKsignsIq2xs));
  std::printf("table ksigns      DS-vs-core diffs: %d/128\n", count_diff(ds_ks, core_grids::kKsignsIq2xs));
  std::printf("table ksigns      FN-vs-DS   diffs: %d/128\n", count_diff(fn_ks, ds_ks));
}

struct TypeJob {
  const char* name;
  gufo::core::GgmlType type;
  std::size_t block_bytes;
  int fn_kernel_type;  // -1 when not run on this copy
  int ds_kernel_type;
  const char* path;
};

void RunJob(const TypeJob& job,
            const std::array<std::array<float, kBlockElems>, 2>& actvecs) {
  if (!job.path) return;
  const auto samples = SampleBlocks(job.path, job.type, job.block_bytes,
                                    /*max_tensors=*/8, /*per_tensor=*/80);
  std::printf("== %s: %zu blocks sampled from %s\n", job.name,
              samples.size(), job.path);
  std::printf("   first sample: tensor=%s block=%llu\n",
              samples.front().tensor.c_str(),
              static_cast<unsigned long long>(samples.front().block_index));
  for (int a = 0; a < 2; ++a) {
    const auto act = QuantizeActivation(actvecs[a]);
    std::vector<double> refs(samples.size());
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < samples.size(); ++i) {
      refs[i] = ReferenceDot(job.type, samples[i].bytes.data(), act);
      ref_sq += refs[i] * refs[i];
    }
    const double ref_floor =
        1e-3 * std::sqrt(ref_sq / static_cast<double>(samples.size()));
    if (job.fn_kernel_type >= 0) {
      const auto got = RunVecdot<qfn_mmq::block_q8_1>(
          VecdotFnKernel, job.fn_kernel_type, samples, job.block_bytes, act);
      Stats st;
      for (std::size_t i = 0; i < samples.size(); ++i)
        Accumulate(st, refs[i], got[i],
                   samples[i].tensor + " blk " +
                       std::to_string(samples[i].block_index),
                   ref_floor);
      char label[64];
      std::snprintf(label, sizeof(label), "FN %s act%d", job.name, a);
      PrintStats(label, st);
    }
    if (job.ds_kernel_type >= 0) {
      std::vector<std::uint8_t> flat;
      flat.reserve(samples.size() * job.block_bytes);
      for (const auto& smp : samples)
        flat.insert(flat.end(), smp.bytes.begin(), smp.bytes.end());
      std::vector<float> got(samples.size());
      if (u1_ds_vecdot(job.ds_kernel_type, flat.data(), job.block_bytes,
                       act.data(), got.data(),
                       static_cast<int>(samples.size())) != 0) {
        std::fprintf(stderr, "u1_ds_vecdot failed\n");
        std::exit(1);
      }
      Stats st;
      for (std::size_t i = 0; i < samples.size(); ++i)
        Accumulate(st, refs[i], got[i],
                   samples[i].tensor + " blk " +
                       std::to_string(samples[i].block_index),
                   ref_floor);
      char label[64];
      std::snprintf(label, sizeof(label), "DS %s act%d", job.name, a);
      PrintStats(label, st);
    }
  }
}

const char* ArgOrEnv(int argc, char** argv, const char* flag,
                     const char* env_name) {
  const std::string prefix = std::string(flag) + "=";
  for (int i = 1; i < argc; ++i)
    if (std::strncmp(argv[i], prefix.c_str(), prefix.size()) == 0)
      return argv[i] + prefix.size();
  return std::getenv(env_name);
}

}  // namespace

int main(int argc, char** argv) {
  const char* p_xxs = ArgOrEnv(argc, argv, "--iq2-xxs", "GUFO_U1_IQ2_XXS_GGUF");
  const char* p_xs = ArgOrEnv(argc, argv, "--iq2-xs", "GUFO_U1_IQ2_XS_GGUF");
  const char* p_s = ArgOrEnv(argc, argv, "--iq2-s", "GUFO_U1_IQ2_S_GGUF");
  const char* p_3x = ArgOrEnv(argc, argv, "--iq3-xxs", "GUFO_U1_IQ3_XXS_GGUF");
  if (!p_xxs && !p_xs && !p_s && !p_3x) {
    std::printf("SKIP: no pinned GGUF inputs supplied\n");
    return 77;
  }
  int device_count = 0;
  CheckHip(hipGetDeviceCount(&device_count), "device count");
  if (device_count == 0) {
    std::printf("SKIP: no HIP device\n");
    return 77;
  }
  CheckHip(hipSetDevice(0), "set device");

  // Two fixed activation vectors: moderate range, and a wide-range one
  // to stress the Q8_1 scales.
  std::array<std::array<float, kBlockElems>, 2> actvecs{};
  std::uint32_t lcg = 0x12345678U;
  for (int i = 0; i < kBlockElems; ++i) {
    lcg = lcg * 1664525U + 1013904223U;
    actvecs[0][i] = static_cast<float>((lcg >> 8) & 0xFFFF) / 32768.0F - 1.0F;
    actvecs[1][i] = 3.25F * std::sin(0.37F * static_cast<float>(i)) +
                    0.75F * std::cos(1.71F * static_cast<float>(i));
  }

  CompareTables();

  const TypeJob jobs[] = {
      {"IQ2_XXS", gufo::core::GgmlType::kIQ2_XXS, 66, 0, 0, p_xxs},
      {"IQ2_XS", gufo::core::GgmlType::kIQ2_XS, 74, 1, 1, p_xs},
      {"IQ2_S", gufo::core::GgmlType::kIQ2_S, 82, 2, -1, p_s},
      {"IQ3_XXS", gufo::core::GgmlType::kIQ3_XXS, 98, 3, -1, p_3x},
  };
  for (const auto& job : jobs) RunJob(job, actvecs);
  std::printf("U1 audit measurement complete\n");
  return 0;
}
