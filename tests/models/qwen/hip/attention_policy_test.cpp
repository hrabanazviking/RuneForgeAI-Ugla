#include "src/families/qwen/hip_common/attention_policy.hpp"

#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

enum class Attempt {
  kTiled,
  kBaseline,
};

int failures{0};

void Check(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

void TestDispatchThresholdAndFallbackOrder() {
  using gufo::hip::detail::AttentionSupportParams;
  using gufo::hip::detail::DispatchPrefillAttention;
  // GEM-10 / REG-021: dispatch is gated on the shape's own tiled
  // admission, not a visible-context floor. A table shape (Zen
  // 32,8,128) attempts the tiled road at 512 and at 1024 alike; a
  // shape admitted nowhere goes straight to the baseline leg; a
  // tiled decline falls through to the baseline leg.
  const AttentionSupportParams zen{.batch_size = 512,
                                   .start_pos = 0,
                                   .max_context = 65536,
                                   .num_heads = 32,
                                   .num_kv_heads = 8,
                                   .head_dim = 128,
                                   .has_k_cache_f16 = true,
                                   .has_v_cache_f16 = true};
  const AttentionSupportParams nowhere{.batch_size = 512,
                                       .start_pos = 0,
                                       .max_context = 65536,
                                       .num_heads = 16,
                                       .num_kv_heads = 4,
                                       .head_dim = 256,
                                       .has_k_cache_f16 = false,
                                       .has_v_cache_f16 = false};
  for (const std::size_t batch : {512U, 1024U}) {
    for (const bool tiled_ok : {false, true}) {
      auto params = zen;
      params.batch_size = batch;
      std::vector<Attempt> attempts;
      DispatchPrefillAttention(
          params,
          [&] {
            attempts.push_back(Attempt::kTiled);
            return tiled_ok;
          },
          [&] { attempts.push_back(Attempt::kBaseline); });
      const auto expected = tiled_ok
                                ? std::vector{Attempt::kTiled}
                                : std::vector{Attempt::kTiled, Attempt::kBaseline};
      Check(attempts == expected,
            "table shape attempts tiled at short and long context");
    }
  }
  std::vector<Attempt> attempts;
  DispatchPrefillAttention(
      nowhere,
      [&] {
        attempts.push_back(Attempt::kTiled);
        return true;
      },
      [&] { attempts.push_back(Attempt::kBaseline); });
  Check(attempts == std::vector{Attempt::kBaseline},
        "shape admitted nowhere goes straight to the baseline leg");
}

void TestBackendSupportPredicates() {
  using gufo::hip::detail::AttentionSupportParams;
  using gufo::hip::detail::IsTiledAttentionSupported;
  const AttentionSupportParams valid{.batch_size = 1024,
                                     .start_pos = 0,
                                     .max_context = 4096,
                                     .num_heads = 24,
                                     .num_kv_heads = 4,
                                     .head_dim = 256,
                                     .has_k_cache_f16 = true,
                                     .has_v_cache_f16 = true};
  Check(IsTiledAttentionSupported(valid),
        "supported native attention geometry");
  auto params = valid;
  params.start_pos = 3072;
  Check(IsTiledAttentionSupported(params),
        "cached prefix reaches exact capacity");
  params.start_pos = 3073;
  Check(!IsTiledAttentionSupported(params), "cached prefix exceeds capacity");
  params = valid;
  params.num_heads = 16;
  Check(!IsTiledAttentionSupported(params), "unsupported query-head count");
  params = valid;
  params.num_kv_heads = 8;
  Check(!IsTiledAttentionSupported(params), "unsupported KV-head count");
  params = valid;
  params.head_dim = 128;
  Check(!IsTiledAttentionSupported(params), "unsupported head dimension");
  params = valid;
  params.batch_size = 0;
  Check(!IsTiledAttentionSupported(params), "empty batch is rejected");
  params = valid;
  params.batch_size = 4096;
  Check(IsTiledAttentionSupported(params), "full capacity is accepted");
  params.batch_size = 4097;
  Check(!IsTiledAttentionSupported(params), "overflowing batch is rejected");
  params = valid;
  params.has_k_cache_f16 = false;
  Check(!IsTiledAttentionSupported(params), "missing K cache is rejected");
  params = valid;
  params.has_v_cache_f16 = false;
  Check(!IsTiledAttentionSupported(params), "missing V cache is rejected");

  using gufo::hip::detail::IsWmmaAttentionSupported;
  Check(IsWmmaAttentionSupported(valid), "WMMA keeps the native geometry");
  const AttentionSupportParams zen{.batch_size = 1024,
                                   .start_pos = 0,
                                   .max_context = 4096,
                                   .num_heads = 32,
                                   .num_kv_heads = 8,
                                   .head_dim = 128,
                                   .has_k_cache_f16 = true,
                                   .has_v_cache_f16 = true};
  Check(IsTiledAttentionSupported(zen), "dense-Qwen3 geometry admitted");
  Check(!IsWmmaAttentionSupported(zen), "WMMA rejects the 128 geometry");
  params = zen;
  params.num_heads = 24;
  Check(!IsTiledAttentionSupported(params), "cross-mutation heads rejected");
  params = zen;
  params.num_kv_heads = 4;
  Check(!IsTiledAttentionSupported(params), "cross-mutation KV heads rejected");
  params = zen;
  params.head_dim = 256;
  Check(!IsTiledAttentionSupported(params), "cross-mutation head dim rejected");
}

void TestPerKernelPredicateTables() {
  using gufo::hip::detail::AttentionShape;
  using gufo::hip::detail::kTiledAttentionShapes;
  using gufo::hip::detail::kWmmaAttentionShapes;
  Check(sizeof(kWmmaAttentionShapes) / sizeof(AttentionShape) == 1,
        "WMMA table holds exactly its one instantiated shape");
  Check(kWmmaAttentionShapes[0] == AttentionShape{24, 4, 256},
        "WMMA table shape is the native geometry");
  Check(sizeof(kTiledAttentionShapes) / sizeof(AttentionShape) == 2,
        "tiled table holds exactly its two instantiated shapes");
  Check(kTiledAttentionShapes[0] == AttentionShape{24, 4, 256},
        "tiled table shape 0 is the native geometry");
  Check(kTiledAttentionShapes[1] == AttentionShape{32, 8, 128},
        "tiled table shape 1 is the dense-Qwen3 geometry");
}

void TestOnlinePredicateAndClassification() {
  using gufo::hip::detail::AttentionSupportParams;
  using gufo::hip::detail::ClassifyPrefillAttention;
  using gufo::hip::detail::IsOnlineAttentionSupported;
  using gufo::hip::detail::PrefillAttentionKernel;
  const AttentionSupportParams native{.batch_size = 512,
                                      .start_pos = 0,
                                      .max_context = 65536,
                                      .num_heads = 24,
                                      .num_kv_heads = 4,
                                      .head_dim = 256,
                                      .has_k_cache_f16 = true,
                                      .has_v_cache_f16 = true};
  Check(ClassifyPrefillAttention(native) == PrefillAttentionKernel::kWmma,
        "native shape classifies WMMA at short context");
  const AttentionSupportParams zen{.batch_size = 512,
                                   .start_pos = 0,
                                   .max_context = 65536,
                                   .num_heads = 32,
                                   .num_kv_heads = 8,
                                   .head_dim = 128,
                                   .has_k_cache_f16 = true,
                                   .has_v_cache_f16 = true};
  Check(ClassifyPrefillAttention(zen) == PrefillAttentionKernel::kTiled,
        "Zen shape below 1024 visible tokens is the tiled leg (GEM-10 / "
        "REG-021: the short leg is tiled-owned)");
  auto zen_long = zen;
  zen_long.batch_size = 1024;
  Check(ClassifyPrefillAttention(zen_long) == PrefillAttentionKernel::kTiled,
        "Zen shape at 1024 visible tokens classifies tiled");
  const AttentionSupportParams online_shape{.batch_size = 20000,
                                            .start_pos = 0,
                                            .max_context = 65536,
                                            .num_heads = 16,
                                            .num_kv_heads = 4,
                                            .head_dim = 256,
                                            .has_k_cache_f16 = false,
                                            .has_v_cache_f16 = false};
  Check(IsOnlineAttentionSupported(online_shape),
        "non-table 256 GQA shape admits the online leg at long context");
  Check(ClassifyPrefillAttention(online_shape) ==
            PrefillAttentionKernel::kOnline,
        "non-table 256 GQA shape classifies online at long context");
  auto online_short = online_shape;
  online_short.batch_size = 512;
  Check(!IsOnlineAttentionSupported(online_short),
        "online leg refuses contexts whose score row fits LDS");
  Check(ClassifyPrefillAttention(online_short) ==
            PrefillAttentionKernel::kBaseline,
        "non-table shape at short context classifies baseline");
  const AttentionSupportParams nowhere{.batch_size = 20000,
                                       .start_pos = 0,
                                       .max_context = 65536,
                                       .num_heads = 8,
                                       .num_kv_heads = 2,
                                       .head_dim = 512,
                                       .has_k_cache_f16 = true,
                                       .has_v_cache_f16 = true};
  Check(!IsOnlineAttentionSupported(nowhere),
        "512 head_dim admits no online leg at long context");
  Check(ClassifyPrefillAttention(nowhere) == PrefillAttentionKernel::kNone,
        "shape admitted nowhere classifies kNone (loud fallback)");
  auto nowhere_bad_gqa = nowhere;
  nowhere_bad_gqa.head_dim = 256;
  nowhere_bad_gqa.num_heads = 22;
  nowhere_bad_gqa.num_kv_heads = 4;
  Check(ClassifyPrefillAttention(nowhere_bad_gqa) ==
            PrefillAttentionKernel::kNone,
        "non-divisible GQA at long context classifies kNone");
  auto zen_huge = zen;
  zen_huge.batch_size = 20000;
  Check(ClassifyPrefillAttention(zen_huge) == PrefillAttentionKernel::kTiled,
        "tiled admission precedes the LDS bound in dispatch order");
}

void TestDecodeSplitPolicy() {
  using gufo::hip::detail::DecodeAttentionScratchElements;
  using gufo::hip::detail::IsFusedQkNormSupported;
  using gufo::hip::detail::IsSplitKDecodeAttentionSupported;
  using gufo::hip::detail::SelectDecodeAttentionSplitCount;

  Check(SelectDecodeAttentionSplitCount(1) == 1,
        "the first decode token uses one online-softmax partition");
  Check(SelectDecodeAttentionSplitCount(127) == 1,
        "decode stays on one partition below 128 tokens");
  Check(SelectDecodeAttentionSplitCount(128) == 32,
        "128-token decode uses parallel attention partitions");
  Check(SelectDecodeAttentionSplitCount(2048) == 32,
        "2K decode uses parallel attention partitions");
  Check(SelectDecodeAttentionSplitCount(8192) == 32,
        "8K decode uses the measured split ceiling");
  Check(SelectDecodeAttentionSplitCount(16384) == 32,
        "16K decode uses the measured split ceiling");
  Check(SelectDecodeAttentionSplitCount(32768) == 32,
        "32K decode caps the partition count");

  Check(IsSplitKDecodeAttentionSupported(4096, 24, 4, 256),
        "Qwen3.8 long-context decode shape supports split-K");
  Check(IsSplitKDecodeAttentionSupported(2048, 24, 4, 256),
        "Qwen3.8 shallow-context decode shape supports split-K");
  Check(!IsSplitKDecodeAttentionSupported(127, 24, 4, 256),
        "very short decode does not use split-K");
  Check(!IsSplitKDecodeAttentionSupported(4096, 24, 0, 256),
        "split-K rejects zero KV heads");
  Check(!IsSplitKDecodeAttentionSupported(4096, 22, 4, 256),
        "split-K rejects non-divisible GQA heads");
  Check(!IsSplitKDecodeAttentionSupported(4096, 24, 4, 128),
        "split-K rejects unsupported head dimensions");
  Check(DecodeAttentionScratchElements(24, 256) ==
            static_cast<std::size_t>(24 * 32 * 258),
        "split-K scratch layout covers stats and partial values");
  Check(IsFusedQkNormSupported(256),
        "fused Q/K norm accepts its shared-memory capacity");
  Check(!IsFusedQkNormSupported(257),
        "fused Q/K norm rejects larger head dimensions");
}

}  // namespace

int main() {
  TestDispatchThresholdAndFallbackOrder();
  TestBackendSupportPredicates();
  TestPerKernelPredicateTables();
  TestOnlinePredicateAndClassification();
  TestDecodeSplitPolicy();
  Check(gufo::hip::detail::BatchedAttentionScoresFitLds(16128),
        "last score row fits alongside the reduction scratch");
  Check(!gufo::hip::detail::BatchedAttentionScoresFitLds(16129),
        "score rows cannot consume the reduction scratch reserve");
  Check(!gufo::hip::detail::BatchedAttentionScoresFitLds(100000),
        "long prefill needs bounded-memory attention");
  if (failures != 0) {
    std::cerr << failures << " Qwen attention policy test(s) failed.\n";
    return 1;
  }
  std::cout << "Qwen attention policy tests passed.\n";
  return 0;
}
