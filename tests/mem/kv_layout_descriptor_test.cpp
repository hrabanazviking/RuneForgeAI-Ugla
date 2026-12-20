// KQ-5 W-DESC: CPU battery for the KQ-1 frozen shared layout
// descriptor (src/mem/kv_layout_descriptor.hpp). Proves, against the
// freeze (KQ-1-FORMAT-SPEC-AND-DESCRIPTOR-FREEZE.md sections 2-4):
//  OFFSETS: governor geometries price exactly (kv_dim 512 -> q8_0
//    row 544 B, kv_dim 1024 -> 1088 B); split-plane v2 payload/scale
//    offsets never overlap and tile the row exactly.
//  SINGLE TABLE: descriptor RowBytes == mem::KvRowBytes for every
//    dtype and geometry, including the refusal cases (kv_dim % 32
//    != 0 on a quantized dtype refuses AS A VALUE, no exception).
//  POSITIONAL: rotation_epoch starts at 0 and rotation_theta
//    snapshots the fixed config's theta (KQ-4 semantics; v1 never
//    increments the epoch).
//  INDEPENDENCE: k_dtype and v_dtype are separate fields; a mixed
//    (q8_0, fp16) descriptor prices each plane by its own dtype.
//  IMMUTABILITY: descriptor fields are const (static_assert).
// Pass criterion: every Check passes; exit code 0.
#include <cstdint>
#include <iostream>
#include <string>
#include <type_traits>

#include "src/mem/kv_layout_descriptor.hpp"

namespace {
int failures = 0;
void Check(bool ok, const std::string& name) {
  std::cout << (ok ? "PASS " : "FAIL ") << name << "\n";
  if (!ok) ++failures;
}
using gufo::mem::KvDtype;
using gufo::mem::KvLayoutDescriptor;
using gufo::mem::PhysicalArrangement;

static_assert(std::is_const_v<decltype(KvLayoutDescriptor::format_version)>);
static_assert(std::is_const_v<decltype(KvLayoutDescriptor::k_dtype)>);
static_assert(std::is_const_v<decltype(KvLayoutDescriptor::v_dtype)>);
static_assert(std::is_const_v<decltype(KvLayoutDescriptor::kv_dim)>);
static_assert(gufo::mem::kKvBlockElements == 32);

void TestBlockTable() {
  Check(gufo::mem::BlockBytes(KvDtype::kQ8_0).value_or(0) == 34,
        "block bytes q8_0 == 34");
  Check(gufo::mem::BlockBytes(KvDtype::kQ4_0).value_or(0) == 18,
        "block bytes q4_0 == 18 (reserved)");
  Check(!gufo::mem::BlockBytes(KvDtype::kFp16).has_value(),
        "block bytes fp16 is n/a");
}

void TestRowBytesMatchesSingleTable() {
  const KvDtype dtypes[] = {KvDtype::kFp16, KvDtype::kQ8_0, KvDtype::kQ4_0};
  const std::uint64_t dims[] = {0, 32, 64, 128, 256, 512, 1024, 2048,
                                33, 100, 511, 1000};
  bool all = true;
  for (KvDtype d : dtypes) {
    for (std::uint64_t dim : dims) {
      const auto desc = gufo::mem::RowBytes(d, dim);
      const std::size_t table = gufo::mem::KvRowBytes(
          d, static_cast<std::size_t>(dim));
      if (table == 0 && dim != 0) {
        if (desc.has_value()) all = false;  // refusal must be a value
      } else if (!desc.has_value() || *desc != table) {
        all = false;
      }
    }
  }
  Check(all, "descriptor RowBytes == KvRowBytes for all dtypes/geometries "
             "incl. refusals");
  Check(gufo::mem::RowBytes(KvDtype::kQ8_0, 512).value_or(0) == 544,
        "governor kv_dim 512 q8_0 row == 544 B");
  Check(gufo::mem::RowBytes(KvDtype::kQ8_0, 1024).value_or(0) == 1088,
        "governor kv_dim 1024 q8_0 row == 1088 B");
  Check(gufo::mem::RowBytes(KvDtype::kFp16, 512).value_or(0) == 1024,
        "governor kv_dim 512 fp16 row == 1024 B");
  Check(!gufo::mem::RowBytes(KvDtype::kQ8_0, 100).has_value(),
        "q8_0 kv_dim 100 refused as value (group-32 rule)");
  Check(!gufo::mem::RowBytes(KvDtype::kQ4_0, 511).has_value(),
        "q4_0 kv_dim 511 refused as value (group-32 rule)");
}

void TestSplitPlaneOffsetsTile() {
  const std::uint64_t dims[] = {32, 512, 1024, 2048};
  bool tile = true;
  bool overlap_free = true;
  for (std::uint64_t dim : dims) {
    const auto blocks = gufo::mem::BlockCount(KvDtype::kQ8_0, dim);
    const auto row = gufo::mem::RowBytes(KvDtype::kQ8_0, dim);
    if (!blocks.has_value() || !row.has_value()) { tile = false; break; }
    // Payload plane occupies [0, B*32); scale plane [B*32, B*34).
    for (std::uint64_t b = 0; b < *blocks; ++b) {
      const auto p = gufo::mem::PayloadOffset(b);
      const auto s = gufo::mem::ScaleOffset(dim, b);
      if (!p.has_value() || !s.has_value()) { tile = false; break; }
      if (*p != b * 32) tile = false;
      if (*s != *blocks * 32 + b * 2) tile = false;
      if (*p + 32 > *blocks * 32) overlap_free = false;  // payload in plane
      if (*s < *blocks * 32 || *s + 2 > *row) overlap_free = false;
    }
    // The two planes tile the row exactly: B*32 + B*2 == RowBytes.
    if (*blocks * 34 != *row) tile = false;
    // One past the last block refuses.
    if (gufo::mem::ScaleOffset(dim, *blocks).has_value()) tile = false;
  }
  Check(tile, "split-plane v2 offsets tile the row exactly");
  Check(overlap_free, "payload and scale planes never overlap");
  Check(gufo::mem::PayloadOffset(3).value_or(0) == 96,
        "PayloadOffset(3) == 96");
  Check(gufo::mem::ScaleOffset(2048, 0).value_or(0) == 2048,
        "ScaleOffset(2048, 0) == 2048 (scale plane after payload)");
  Check(gufo::mem::ScaleOffset(2048, 63).value_or(0) == 2048 + 126,
        "ScaleOffset(2048, 63) == 2174");
  Check(!gufo::mem::ScaleOffset(100, 0).has_value(),
        "ScaleOffset refuses unrepresentable row as value");
  Check(!gufo::mem::PayloadOffset(std::uint64_t{1} << 62).has_value(),
        "PayloadOffset overflow refuses as value (checked 64-bit)");
}

gufo::mem::KvLayoutDescriptorParams GovernorParams() {
  gufo::mem::KvLayoutDescriptorParams p;
  p.k_dtype = KvDtype::kQ8_0;
  p.v_dtype = KvDtype::kQ8_0;
  p.head_dim = 256;
  p.kv_heads = 2;  // kv_dim 512 (qwen4exp / qwen38 governor geometry)
  p.capacity_tokens = 1024;
  p.positional.rope_theta = 10000.0;
  p.positional.rotary_dim = 256;
  p.positional.max_context = 131072;
  return p;
}

void TestDescriptor() {
  const auto desc = gufo::mem::TryCreateKvLayoutDescriptor(GovernorParams());
  Check(desc.has_value(), "governor descriptor created");
  if (!desc.has_value()) return;
  Check(desc->format_version == gufo::mem::kKvFormatVersion,
        "format_version stamped");
  Check(desc->layout_version == 2 &&
            desc->physical_arrangement == PhysicalArrangement::kSplitPlaneV2,
        "layout_version 2 == split-plane v2");
  Check(desc->block_elements == 32, "block_elements == 32");
  Check(desc->kv_dim == 512, "kv_dim == kv_heads * head_dim == 512");
  Check(desc->KRowBytes().value_or(0) == 544 &&
            desc->VRowBytes().value_or(0) == 544,
        "descriptor K/V row bytes == 544");
  Check(desc->PlaneBytes(KvDtype::kQ8_0).value_or(0) == 544ULL * 1024ULL,
        "plane bytes == row bytes * capacity_tokens");
  Check(desc->RowOffset(KvDtype::kQ8_0, 3).value_or(0) == 544ULL * 3ULL,
        "row 3 begins at 3 * RowBytes");
  Check(!desc->RowOffset(KvDtype::kQ8_0, 1024).has_value(),
        "row at capacity refused as value");
  Check(desc->PayloadOffsetFor(KvDtype::kQ8_0, 15).value_or(0) == 480 &&
            desc->ScaleOffsetFor(KvDtype::kQ8_0, 15).value_or(0) == 512 + 30,
        "descriptor payload/scale offsets match frozen formulas");
  // Positional defaults (KQ-4 semantics).
  Check(desc->positional.rotation_epoch == 0, "rotation_epoch starts at 0");
  Check(desc->positional.rotation_theta == 10000.0,
        "rotation_theta snapshots the fixed config theta");
  Check(!desc->positional.mutable_config, "v1 positional config is fixed");
  Check(desc->execution_mode == gufo::mem::ExecutionMode::kOrdinary,
        "execution mode defaults to ordinary");
  Check(!desc->kernel_compatibility.store &&
            !desc->kernel_compatibility.scalar_decode &&
            !desc->kernel_compatibility.split_prefill &&
            !desc->kernel_compatibility.wmma_stretch,
        "kernel compatibility claims nothing before KQ-8/KQ-9");
}

void TestIndependenceAndRefusals() {
  auto mixed_params = GovernorParams();
  mixed_params.v_dtype = KvDtype::kFp16;  // (q8_0, fp16): independent fields
  const auto mixed = gufo::mem::TryCreateKvLayoutDescriptor(mixed_params);
  Check(mixed.has_value() && mixed->k_dtype == KvDtype::kQ8_0 &&
            mixed->v_dtype == KvDtype::kFp16,
        "k_dtype / v_dtype are independent fields");
  Check(mixed.has_value() && mixed->KRowBytes().value_or(0) == 544 &&
            mixed->VRowBytes().value_or(0) == 1024,
        "mixed pair prices each plane by its own dtype");

  auto bad_params = GovernorParams();
  bad_params.head_dim = 100;  // kv_dim 200, not divisible by 32
  bad_params.kv_heads = 2;
  Check(!gufo::mem::TryCreateKvLayoutDescriptor(bad_params).has_value(),
        "quantized kv_dim % 32 != 0 descriptor refused as value");

  auto v1_params = GovernorParams();
  v1_params.physical_arrangement = PhysicalArrangement::kInterleavedV1;
  Check(!gufo::mem::TryCreateKvLayoutDescriptor(v1_params).has_value(),
        "interleaved v1 expressible but never shipped (creation refused)");

  const auto a = gufo::mem::TryCreateKvLayoutDescriptor(GovernorParams());
  const auto b = gufo::mem::TryCreateKvLayoutDescriptor(GovernorParams());
  Check(a.has_value() && b.has_value() && a->SerializationCompatibleWith(*b),
        "identical descriptors are serialization-compatible");
  Check(a.has_value() && mixed.has_value() &&
            !a->SerializationCompatibleWith(*mixed),
        "cross-format pair is serialization-incompatible (refused by name, "
        "never converted)");
}
}  // namespace

int main() {
  TestBlockTable();
  TestRowBytesMatchesSingleTable();
  TestSplitPlaneOffsetsTile();
  TestDescriptor();
  TestIndependenceAndRefusals();
  std::cout << (failures == 0 ? "ALL PASS" : "FAILURES") << " failures="
            << failures << "\n";
  return failures == 0 ? 0 : 1;
}
