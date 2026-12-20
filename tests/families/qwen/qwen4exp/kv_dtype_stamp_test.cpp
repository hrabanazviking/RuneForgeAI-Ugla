// KV-03 (MC6 M4) -- F1 restore-refusal battery, CPU form (W16's test:
// capture at dtype A, restore into a stamp-B slot, assert REFUSAL --
// for RAM, disk, and shared-remap paths separately).
//
// The three paths refuse through two mechanisms, and this battery
// pins each mechanism at the level it operates:
//  * RAM checkpoint restore: the adapter's Validate() gate -- the
//    checkpoint header attests a dtype (KvCheckpointDtype, with the
//    pre-M4 version-2 header attesting fp16 by the migration rule)
//    and KvRestoreDtypeAllowed refuses any slot stamp != attested.
//  * Disk restore: the manifest's compatibility digest is SHA-256 of
//    the adapter's CompatibilityIdentity; AppendKvDtypeIdentityMarker
//    folds the dtype into that identity, so a stamp-B pool's digest
//    never matches a dtype-A checkpoint (and the fp16 identity is
//    byte-identical to the pre-M4 identity -- missing = fp16).
//  * Shared remap: BeginSharedRestore is guarded by the same
//    CompatibilityIdentity equality, so the identity cases above are
//    its refusal proof as well.
// Plus the layout half of F1: the ContinuationLayout component
// descriptors price K/V rows at the stamp (KvRowBytes), the pooled
// indexer components stay fp16 at every stamp, and the layout's
// per-frontier row totals order q4_0 < q8_0 < fp16 (the W07 section 7
// fit-interaction ordering, at layout level; the device-level
// SessionBytes form runs in qwen4exp_kv_dtype_bytes_test).
// Fixture: the synthetic Qwen4 Config from qwen4exp_geometry_test.
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/continuation_layout.hpp"
#include "src/families/qwen/qwen4exp_engine/kv_dtype_stamp.hpp"

namespace mem = gufo::mem;
namespace {
using namespace gufo::models::qwen4exp;
int g_failures = 0;
void Check(bool ok, std::string_view what) {
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}
Config Qwen4Config() {
  Config c;
  c.num_layers = 40; c.num_layers_all = 40; c.hidden_size = 2048;
  c.context_length = 1048576; c.rms_eps = 1e-6F;
  c.hc_count = 4; c.hc_low_rank = 256; c.full_attention_interval = 4;
  c.num_heads = 16; c.num_kv_heads = 2; c.head_dim = 256;
  c.rotary_dim = 64; c.rope_theta = 1e7F; c.rope_sections = {11, 11, 10, 0};
  c.indexer_heads = 4; c.indexer_head_dim = 128; c.indexer_top_k = 2048;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4; c.ssm_head_dim = 128; c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 32; c.ssm_inner_size = 4096;
  c.num_experts = 256; c.num_experts_used = 8; c.expert_ff = 512;
  c.shared_expert_ff = 512;
  c.ple_layer = 1; c.ple_ngram_size = 3; c.ple_heads_per_ngram = 8;
  c.ple_heads = 16; c.ple_head_dim = 128; c.ple_conv_kernel = 4;
  c.ple_eos_token = 248044;
  for (std::uint32_t h = 0; h < 16; ++h) {
    c.ple_head_offsets[h] = h * 1000; c.ple_head_vocab[h] = 1000;
  }
  c.ple_rows = 16000;
  c.vocab_size = 248320;
  return c;
}
std::size_t RowBytesFor(const ContinuationLayout& layout,
                        ContinuationPart part) {
  for (const auto& component : layout.Components())
    if (component.part == part) return component.descriptor.row_bytes;
  return 0;
}
}  // namespace

int main() {
  using mem::KvDtype;
  const Config config = Qwen4Config();
  const std::size_t kv_dim = config.AttentionKvDim();
  Check(kv_dim == 512, "fixture kv_dim is 512");

  // ---- Layout descriptors carry the stamp (F1, part 1) ----
  const ContinuationLayout fp16(config, false, 4096, KvDtype::kFp16, 0);
  const ContinuationLayout q8(config, false, 4096, KvDtype::kQ8_0, 0);
  const ContinuationLayout q4(config, false, 4096, KvDtype::kQ4_0, 0);
  Check(RowBytesFor(fp16, ContinuationPart::kKey) == 1024,
        "fp16 K row is 1024 B");
  Check(RowBytesFor(q8, ContinuationPart::kKey) == 544,
        "q8_0 K row is 544 B");
  Check(RowBytesFor(q4, ContinuationPart::kKey) == 288,
        "q4_0 K row is 288 B");
  Check(RowBytesFor(q8, ContinuationPart::kValue) ==
            mem::KvRowBytes(KvDtype::kQ8_0, kv_dim),
        "V rows price at the stamp too");
  // Pooled indexer keys are not KV: fp16 at every stamp.
  Check(RowBytesFor(q4, ContinuationPart::kPooledKeys) ==
            std::size_t{config.indexer_head_dim} * 2,
        "pooled keys stay fp16 under a q4_0 stamp");
  Check(fp16.kv_dtype() == KvDtype::kFp16 && q8.kv_dtype() == KvDtype::kQ8_0,
        "layout reports its stamp");
  // Fit-interaction ordering at a frontier (W07 section 7 case 4).
  const auto total = [](const ContinuationLayout& layout) {
    return layout.RowBytes(1024, 0, 256, 0);
  };
  Check(total(q4) < total(q8) && total(q8) < total(fp16),
        "frontier row bytes order q4_0 < q8_0 < fp16");

  // ---- RAM path: the checkpoint-header gate (F1, part 2) ----
  // A version-3 header attests its code; only the equal stamp restores.
  Check(KvRestoreDtypeAllowed(
            KvCheckpointDtype(3, KvDtypeCode(KvDtype::kQ8_0)),
            KvDtype::kQ8_0),
        "RAM: q8_0 checkpoint into q8_0 slot restores");
  Check(!KvRestoreDtypeAllowed(
            KvCheckpointDtype(3, KvDtypeCode(KvDtype::kQ8_0)),
            KvDtype::kFp16),
        "RAM: q8_0 checkpoint into fp16 slot is REFUSED");
  Check(!KvRestoreDtypeAllowed(
            KvCheckpointDtype(3, KvDtypeCode(KvDtype::kFp16)),
            KvDtype::kQ4_0),
        "RAM: fp16 checkpoint into q4_0 slot is REFUSED");
  // Migration rule: a pre-M4 version-2 header attests fp16, forever.
  Check(KvCheckpointDtype(2, 0) == KvDtype::kFp16,
        "RAM: version-2 header attests fp16 (migration rule)");
  Check(KvRestoreDtypeAllowed(KvCheckpointDtype(2, 0), KvDtype::kFp16),
        "RAM: pre-M4 checkpoint restores into an fp16 slot");
  Check(!KvRestoreDtypeAllowed(KvCheckpointDtype(2, 0), KvDtype::kQ8_0),
        "RAM: pre-M4 checkpoint into a q8_0 slot is REFUSED");
  // Unknown versions / codes attest nothing and refuse everywhere.
  Check(!KvCheckpointDtype(99, KvDtypeCode(KvDtype::kFp16)).has_value(),
        "RAM: unknown header version attests nothing");
  Check(!KvRestoreDtypeAllowed(KvCheckpointDtype(99, 1), KvDtype::kFp16),
        "RAM: unknown header version is REFUSED");
  Check(!KvCheckpointDtype(3, 77).has_value(),
        "RAM: unknown dtype code attests nothing");

  // ---- Disk + shared paths: the compatibility identity (F1, part 3)
  const std::vector<std::uint8_t> legacy = {'s', 'c', 'h', 'e', 'm', 'a', '='};
  auto identity_for = [&](KvDtype dtype) {
    auto identity = legacy;
    AppendKvDtypeIdentityMarker(&identity, dtype);
    return identity;
  };
  Check(identity_for(KvDtype::kFp16) == legacy,
        "disk/shared: fp16 identity is byte-identical to pre-M4");
  Check(identity_for(KvDtype::kQ8_0) != identity_for(KvDtype::kFp16),
        "disk/shared: q8_0 identity differs from fp16 (digest mismatch "
        "refuses the restore)");
  Check(identity_for(KvDtype::kQ4_0) != identity_for(KvDtype::kQ8_0),
        "disk/shared: q4_0 identity differs from q8_0");
  Check(identity_for(KvDtype::kQ8_0) == identity_for(KvDtype::kQ8_0),
        "disk/shared: same stamp, same identity (restore proceeds)");

  // ---- KQ-11: the refusal's canonical name (Validate has no channel)
  Check(KvRestoreRefusalName(KvDtype::kQ8_0, KvDtype::kFp16) ==
            "kv dtype mismatch: checkpoint=q8_0 slot=fp16",
        "KQ-11: refusal name spells checkpoint and slot dtypes");
  Check(KvRestoreRefusalName(KvDtype::kFp16, KvDtype::kQ8_0) ==
            "kv dtype mismatch: checkpoint=fp16 slot=q8_0",
        "KQ-11: refusal name, reverse direction");
  Check(KvRestoreRefusalName(std::nullopt, KvDtype::kFp16) ==
            "kv dtype mismatch: checkpoint=unknown slot=fp16",
        "KQ-11: refusal name for an unattested checkpoint");
  Check(KvRestoreRefusalName(KvCheckpointDtype(2, 0), KvDtype::kQ8_0) ==
            "kv dtype mismatch: checkpoint=fp16 slot=q8_0",
        "KQ-11: pre-M4 checkpoint names as fp16 in a refusal");

  if (g_failures == 0)
    std::cout << "qwen4exp_kv_dtype_stamp_test: all checks passed\n";
  return g_failures == 0 ? 0 : 1;
}
