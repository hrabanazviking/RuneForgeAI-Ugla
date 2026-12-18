// Continuation layout geometry for the qwen4exp family: ctor validation
// (PLE geometry, DFlash2 window header, size-overflow) and the pooled
// frontier contract that ContinuationAdapter::PrefillCheckpointPositions
// relies on. CPU-only: links the HIP-free engine_host library.
//
// F1 is pinned at the Positions level: the adapter entry point needs a
// live HIP session, but its whole defect was passing a frontier value
// (the live session's pooled blocks) that Positions may reject for the
// requested boundary. The boundary-derived frontier the adapter now
// computes -- boundary/compress_ratio once boundary passes
// indexer_top_k, else 0 (no pooling has run for rows still inside the
// raw ring, whose capacity covers indexer_top_k) -- is pinned here,
// together with the rejection of the stale live frontier.
#include "src/families/qwen/qwen4exp_engine/continuation_layout.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace q = gufo::models::qwen4exp;

namespace {
int failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

template <class F>
bool Rejects(F&& fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

// A small but complete geometry: three GDN layers, one full-attention
// layer, sparse indexer with top_k 2048 and ratio 4.
q::Config Base() {
  q::Config c;
  c.num_layers = 4;
  c.num_layers_all = 4;
  c.hidden_size = 256;
  c.vocab_size = 1000;
  c.context_length = 8192;
  c.hc_count = 4;
  c.hc_low_rank = 64;
  c.full_attention_interval = 4;
  c.num_heads = 8;
  c.num_kv_heads = 2;
  c.head_dim = 64;
  c.indexer_heads = 4;
  c.indexer_head_dim = 128;
  c.indexer_top_k = 2048;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 128;
  c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 48;
  c.ssm_inner_size = 6144;
  return c;
}

q::Config Ple() {
  q::Config c = Base();
  c.ple_layer = 1;
  c.ple_ngram_size = 3;
  c.ple_heads_per_ngram = 8;
  c.ple_heads = 16;
  c.ple_head_dim = 160;
  c.ple_conv_kernel = 4;
  return c;
}

std::uint32_t Frontier(const q::ContinuationLayout& layout,
                       q::ContinuationPart part,
                       const std::vector<gufo::cache::ComponentPosition>& pos) {
  for (std::size_t i = 0; i < pos.size(); ++i)
    if (layout.Components()[i].part == part)
      return static_cast<std::uint32_t>(pos[i].valid_rows);
  return 0;
}

void TestBaseline() {
  const q::ContinuationLayout layout(Base(), false, 4096, 0);
  Check(layout.Components().size() == 13, "baseline component inventory");
  Check(layout.RawCapacity() == 2048, "raw ring covers indexer_top_k");
  // Private state: logits 1000*4 + metadata 160 + 3 linear layers of
  // (conv 3*10240*4 + recurrent 48*128*128*4) + raw ring 2048*128*4.
  Check(layout.PrivateBytes() == 10858560, "baseline private bytes");
  const auto pos = layout.Positions(100, 0, 0, 0);
  Check(Frontier(layout, q::ContinuationPart::kKey, pos) == 100,
        "key frontier follows target");
  Check(Frontier(layout, q::ContinuationPart::kPooledKeys, pos) == 0,
        "pooled frontier follows blocks");
}

void TestBoundaryFrontier() {
  const q::ContinuationLayout layout(Base(), false, 4096, 0);
  // Boundary inside the raw ring (<= indexer_top_k): the boundary-derived
  // pooled frontier is 0 and Positions accepts it.
  const auto in_ring = layout.Positions(1500, 0, 0, 0);
  Check(Frontier(layout, q::ContinuationPart::kPooledKeys, in_ring) == 0,
        "in-ring boundary has no pooled blocks");
  // The stale live frontier the adapter used to pass: a restored session
  // can hold more pooled blocks than boundary/compress_ratio, and
  // Positions refuses it -- the spurious in-pass checkpoint refusal.
  Check(Rejects([&] { (void)layout.Positions(1500, 0, 400, 0); }),
        "stale pooled frontier beyond boundary/ratio is rejected");
  // Boundary past indexer_top_k: pooling has run, frontier is derived
  // from the boundary alone.
  const auto pooled = layout.Positions(4096, 0, 4096 / 4, 0);
  Check(Frontier(layout, q::ContinuationPart::kPooledKeys, pooled) == 1024,
        "pooled frontier is boundary/ratio past top_k");
  // Same derivation on the MTP draft side (draft = boundary - 1).
  const q::ContinuationLayout mtp(Base(), true, 4096, 8);
  const auto draft_ring = mtp.Positions(1500, 1499, 0, 0);
  Check(Frontier(mtp, q::ContinuationPart::kDraftPooledKeys, draft_ring) == 0,
        "in-ring draft boundary has no pooled blocks");
  const auto draft_pooled = mtp.Positions(4096, 4095, 1024, 4095 / 4);
  Check(Frontier(mtp, q::ContinuationPart::kDraftPooledKeys, draft_pooled) ==
            1023,
        "draft pooled frontier is draft/ratio past top_k");
  Check(Rejects([&] { (void)mtp.Positions(4096, 4095, 1024, 2000); }),
        "stale draft pooled frontier is rejected");
}

void TestDraftWindowHeader() {
  // The load path subtracts sizeof(Dflash2::WindowHeader) (64) from the
  // component size; a nonzero window smaller than the header underflows.
  for (std::size_t bytes : {std::size_t{1}, std::size_t{32}, std::size_t{63}})
    Check(Rejects([&] {
            q::ContinuationLayout bad(Base(), false, 4096, 0, bytes);
          }),
          "draft window below the header size is rejected");
  for (std::size_t bytes : {std::size_t{0}, std::size_t{64}, std::size_t{4096}})
    Check(!Rejects([&] {
            q::ContinuationLayout ok(Base(), false, 4096, 0, bytes);
          }),
          "zero or header-sized draft window is accepted");
}

void TestPleValidation() {
  const q::ContinuationLayout good(Ple(), false, 4096, 0);
  bool has_history = false;
  for (const auto& component : good.Components())
    has_history |= component.part == q::ContinuationPart::kPleHistory;
  Check(has_history, "valid PLE geometry adds the history component");
  Check(Rejects([&] {
          q::Config c = Ple();
          c.ple_conv_kernel = 0;  // PleConvHistory() underflows in uint32_t
          q::ContinuationLayout bad(c, false, 4096, 0);
        }),
        "ple_conv_kernel == 0 is rejected");
  Check(Rejects([&] {
          q::Config c = Ple();
          c.ple_ngram_size = 0;
          q::ContinuationLayout bad(c, false, 4096, 0);
        }),
        "ple_ngram_size == 0 is rejected");
  Check(Rejects([&] {
          q::Config c = Ple();
          c.ple_ngram_size = 1;
          q::ContinuationLayout bad(c, false, 4096, 0);
        }),
        "ple_ngram_size == 1 is rejected");
  Check(Rejects([&] {
          q::Config c = Ple();
          c.ple_head_dim = 0;
          q::ContinuationLayout bad(c, false, 4096, 0);
        }),
        "ple_head_dim == 0 is rejected");
  Check(Rejects([&] {
          q::Config c = Ple();
          c.ple_layer = 4;  // == num_layers
          q::ContinuationLayout bad(c, false, 4096, 0);
        }),
        "ple_layer outside the trunk is rejected");
}

void TestSizeOverflow() {
  // Recurrent state would be 2^22 * 2^22 * 2^22 * 4 bytes: the unchecked
  // product wraps size_t (to 0), the checked one must throw.
  Check(Rejects([&] {
          q::Config c = Base();
          c.ssm_head_dim = 1u << 22;
          c.ssm_num_v_heads = 1u << 22;
          q::ContinuationLayout bad(c, false, 4096, 0);
        }),
        "overflowing recurrent state size is rejected");
}
}  // namespace

int main() {
  TestBaseline();
  TestBoundaryFrontier();
  TestDraftWindowHeader();
  TestPleValidation();
  TestSizeOverflow();
  if (failures) {
    std::fprintf(stderr, "qwen4exp continuation layout: %d FAILURES\n",
                 failures);
    return 1;
  }
  std::printf("qwen4exp continuation layout: PASS\n");
  return 0;
}
