#include "hip/executor.hpp"

#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;
using Exec = g4::rocm::Executor;

namespace {
/// E4B-shaped synthetic config (42 layers, hidden 2560, PLE 256x42,
/// 8 heads, sliding pattern with a global layer every fifth block).
g4::Config E4bLike() {
  g4::Config c;
  c.num_layers = 42;
  c.hidden_size = 2560;
  c.ffn_size = 10240;
  c.num_heads = 8;
  c.head_dim_global = 512;
  c.head_dim_sliding = 256;
  c.sliding_window = 1024;
  c.per_layer_input_dim = 256;
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    const bool sliding = l % 5 != 4;
    c.sliding.push_back(sliding ? 1 : 0);
    c.kv_heads.push_back(sliding ? 8 : 2);
  }
  return c;
}
/// 26B-A4B-shaped synthetic config (30 layers, hidden 2816, MoE).
g4::Config MoeLike() {
  g4::Config c = E4bLike();
  c.num_layers = 30;
  c.hidden_size = 2816;
  c.ffn_size = 2112;
  c.per_layer_input_dim = 0;
  c.num_experts = 128;
  c.experts_used = 8;
  c.expert_ffn_size = 704;
  c.sliding.clear();
  c.kv_heads.clear();
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    const bool sliding = l % 5 != 4;
    c.sliding.push_back(sliding ? 1 : 0);
    c.kv_heads.push_back(sliding ? 8 : 2);
  }
  return c;
}
void CheckShape(const g4::Config& c, std::uint32_t rows,
                std::uint32_t logit_rows, std::uint32_t ctx,
                const char* what) {
  const auto b = Exec::ScratchBreakdownOf(c, nullptr, 262144, 8192, 8192,
                                          rows, logit_rows, ctx);
  const std::size_t exact =
      Exec::ScratchBytes(c, nullptr, 262144, 8192, 8192, rows, logit_rows, ctx);
  Require(b.total == exact, std::string(what) + ": breakdown total == ScratchBytes");
  const std::size_t sum = b.core + b.logits + b.partials + b.wmma + b.q8 +
                          b.x_half + b.moe + b.draft + b.ple +
                          256 /*sync word, aligned*/;
  Require(sum == b.total, std::string(what) + ": sections sum to total (" +
                              std::to_string(sum) + " vs " +
                              std::to_string(b.total) + ")");
  std::cout << what << ": rows=" << rows << " logit_rows=" << logit_rows
            << " ctx=" << ctx << " core=" << b.core << " logits=" << b.logits
            << " partials=" << b.partials << " wmma=" << b.wmma
            << " q8=" << b.q8 << " x_half=" << b.x_half << " moe=" << b.moe
            << " draft=" << b.draft << " ple=" << b.ple
            << " total=" << b.total << " arena=" << Exec::ArenaBytes(b.total)
            << "\n";
  const std::size_t arena = Exec::ArenaBytes(b.total);
  Require(arena > b.total, std::string(what) + ": arena carries headroom");
  Require(arena - b.total <= (std::size_t{2} << 20) * 2 + b.total / 16,
          std::string(what) + ": headroom within the filed rule");
}
}  // namespace

int main() {
  return gemma4_test::Run([] {
    const g4::Config e4b = E4bLike();
    const g4::Config moe = MoeLike();
    // Production shape: rows = prefill_chunk 2048 + kSplitRows 16.
    CheckShape(e4b, 2064, 64, 4096, "e4b production ctx4096");
    CheckShape(e4b, 2064, 64, 8192, "e4b production ctx8192");
    CheckShape(e4b, 2064, 64, 24576, "e4b production ctx24576");
    CheckShape(e4b, 16, 16, 4096, "e4b decode-only rows");
    CheckShape(moe, 2064, 64, 4096, "moe production ctx4096");
    // Section presence by family.
    const auto e = Exec::ScratchBreakdownOf(e4b, nullptr, 262144, 8192, 8192, 2064, 64, 4096);
    Require(e.ple > 0 && e.moe == 0 && e.draft == 0, "e4b: PLE present, MoE/draft absent");
    Require(e.q8 > 0 && e.x_half > 0, "e4b wide shape: q8/x_half carved");
    const auto d = Exec::ScratchBreakdownOf(e4b, nullptr, 262144, 8192, 8192, 16, 16, 4096);
    Require(d.q8 == 0 && d.x_half == 0, "decode shape: q8/x_half not carved");
    Require(d.total < e.total, "decode shape peak below production peak");
    const auto m = Exec::ScratchBreakdownOf(moe, nullptr, 262144, 8192, 8192, 2064, 64, 4096);
    Require(m.moe > 0 && m.ple == 0, "moe: expert regions present, PLE absent");
    // Context growth lives in partials only: core/logits are context-free.
    const auto c8 = Exec::ScratchBreakdownOf(e4b, nullptr, 262144, 8192, 8192, 2064, 64, 8192);
    const auto c24 = Exec::ScratchBreakdownOf(e4b, nullptr, 262144, 8192, 8192, 2064, 64, 24576);
    Require(c24.partials >= c8.partials && c24.core == c8.core &&
                c24.logits == c8.logits,
            "context growth confined to partials");
    // Headroom rule exact values.
    Require(Exec::ArenaBytes(0) == (std::size_t{2} << 20), "arena(0) = guard only");
    Require(Exec::ArenaBytes(16u << 20) == (16u << 20) + (std::size_t{2} << 20),
            "arena(16MiB): page-aligned, 2MiB guard dominates 1MiB sixth");
  });
}
