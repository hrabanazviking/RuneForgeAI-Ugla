#ifndef GUFO_MODELS_GEMMA4_KERNELS_ROCM_EXECUTOR_HPP_
#define GUFO_MODELS_GEMMA4_KERNELS_ROCM_EXECUTOR_HPP_

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "hip/candidates.hpp"
#include "hip/logpartition.hpp"
#include "hip/device_model.hpp"
#include "hip/kernels.hpp"
#include "kv_cache_format.hpp"
#include "graph_telemetry.hpp"
#include "ple_telemetry.hpp"

namespace gufo::models::gemma4 {
struct MtpCandidateLogits;
class ContinuationHooks;
class ContinuationFences;
}  // namespace gufo::models::gemma4

namespace gufo::models::gemma4::rocm {

/// A step's draft token, or none to end the chain before it; `last` keeps
/// the token and ends the chain after it.
struct DraftProposal {
  std::optional<std::int32_t> token;
  bool last{false};
};

/// The drafter head rows a chain scores: the leading kDraftHeadRows rows of
/// the ordered head plus the session's table rows, which hold `table`'s
/// tokens; otherwise (or with more than one chain) the whole head.
struct DraftHead {
  bool small{false};
  std::span<const std::int32_t> table;
};

/// Picks the next draft from the drafter's top candidate logits.
using DraftProposer = std::function<DraftProposal(const MtpCandidateLogits&)>;

/// One session's attention state. Global layers keep every position in a
/// token-major binary16 cache; sliding layers keep a ring of `ring` slots,
/// at least window + the largest forward, so no forward overwrites a key
/// still inside a live window and rollback only moves the frontier.
struct KvCache {
  ~KvCache();
  void* allocation{nullptr};
  /// F16-118: host pointer of a pinned-placement allocation (the
  /// hipHostMalloc pointer `allocation` was derived from); null under
  /// the device/managed placements, where `allocation` is hipFree'd.
  void* allocation_host{nullptr};
  std::size_t bytes{0};
  std::uint32_t max_context{0};
  std::uint32_t ring{0};
  /// Storage format of the K/V regions below; every consumer of the
  /// cache honors it (KvCacheFormatName gives its text form).
  KvCacheFormat format{KvCacheFormat::kF16};
  /// Per layer, binary16: whole keys, or their rotated dims where keys are
  /// derived from V (Executor::KeyWidths).
  std::vector<std::uint16_t*> k;
  std::vector<std::uint16_t*> v;  ///< Per layer, binary16.
  /// Target post-norm hidden state of the frontier token (MTP draft input).
  float* hidden{nullptr};
  /// kSplitRows slots of the same for lookahead rows a prefill computed past
  /// the frontier (Session::Sync), adopted if a later Sync stops there.
  float* ahead_hidden{nullptr};
  /// Logit row of the frontier token while the owning Session keeps it on
  /// the device (CommitLogits; greedy decode never reads it on the host).
  float* logits{nullptr};
  /// kDraftTableRows drafter head rows (LoadDraftTable) when the head is
  /// ordered (DeviceModel::draft_head_tokens), else null.
  void* draft_table{nullptr};
  /// Positions [written_from, written_to) span every row Forward and MoveKey
  /// wrote since the owner last reset them (Session's shared snapshot
  /// blocks); a new cache counts as written everywhere.
  std::uint32_t written_from{0};
  std::uint32_t written_to{UINT32_MAX};
  /// Called before every row Forward and MoveKey write (component cache).
  ContinuationHooks* hooks{nullptr};
};

/// Image soft-token rows of one forward: rows [row, row + count) take
/// `embedding` (device FP32 [count][hidden]) unscaled in place of their token
/// embeddings and attend to each other bidirectionally in sliding layers.
struct ImageRows {
  std::uint32_t row;
  std::uint32_t count;
  const float* embedding;
};

/// Depth bucket width (positions) for the F16-054 graph cache:
/// captures are keyed by exact position, and the bucket records
/// which split-count regime (census B1) a capture belongs to.
inline constexpr std::uint32_t kGraphBucketDepth = 256;

/// Runs the Gemma 4 graph on device-resident weights. Scratch is shared by
/// every session; calls are serialized on one stream.
class Executor {
public:
  /// `max_rows` bounds one forward (prefill chunk); `max_logit_rows` bounds
  /// how many rows of one forward may request logits.
  Executor(const DeviceModel& model, std::uint32_t max_rows,
           std::uint32_t max_logit_rows, std::uint32_t max_context,
           KvCacheFormat kv_format = KvCacheFormat::kF16,
           std::uint32_t loop_passes = 1, double loop_omega = 0.0);
  ~Executor();
  Executor(const Executor&) = delete;
  Executor& operator=(const Executor&) = delete;

  [[nodiscard]] static std::size_t ScratchBytes(
      const Config& config, const Config* draft, std::uint32_t vocab,
      std::size_t max_cols, std::size_t max_half_cols, std::uint32_t max_rows,
      std::uint32_t max_logit_rows, std::uint32_t max_context);
  /// F16-120: per-region peak of the scratch plan (ARENA.md). Every
  /// region is carved at its widest shape at construction, so the plan
  /// total IS the true peak: no region grows during a forward.
  struct ScratchBreakdown {
    std::size_t core{0};      ///< tokens/x/h/q/k/v/attn/o/gate/up/act+sync
    std::size_t logits{0};    ///< hsel + logits rows
    std::size_t partials{0};  ///< attention partials
    std::size_t wmma{0};      ///< WMMA GEMV pack scratch
    std::size_t q8{0};        ///< quantized-activation rows (wide shapes)
    std::size_t x_half{0};    ///< binary16 activation rows (wide shapes)
    std::size_t moe{0};       ///< routed-expert regions (0 when dense)
    std::size_t draft{0};     ///< MTP drafter regions (0 without a draft)
    std::size_t ple{0};       ///< PLE regions (0 without PLE)
    std::size_t total{0};     ///< exact peak == ScratchBytes(same args)
  };
  [[nodiscard]] static ScratchBreakdown ScratchBreakdownOf(
      const Config& config, const Config* draft, std::uint32_t vocab,
      std::size_t max_cols, std::size_t max_half_cols, std::uint32_t max_rows,
      std::uint32_t max_logit_rows, std::uint32_t max_context);
  /// F16-120 headroom rule (ARENA.md): the arena allocation is the exact
  /// peak rounded up to a 2 MiB page plus a guard of max(2 MiB, peak/16).
  /// The guard tail is never carved or touched; it absorbs shape terms a
  /// future rung adds between measurements. Admission prices ArenaBytes,
  /// not the exact peak, so the priced figure is the allocated figure.
  [[nodiscard]] static std::size_t ArenaBytes(std::size_t peak) noexcept {
    constexpr std::size_t kPage = std::size_t{2} << 20;
    const std::size_t rounded = (peak + kPage - 1) / kPage * kPage;
    const std::size_t guard = std::max(kPage, peak / 16);
    return rounded + guard;
  }
  [[nodiscard]] static std::size_t ArenaBytesFor(
      const Config& config, const Config* draft, std::uint32_t vocab,
      std::size_t max_cols, std::size_t max_half_cols, std::uint32_t max_rows,
      std::uint32_t max_logit_rows, std::uint32_t max_context) {
    return ArenaBytes(ScratchBytes(config, draft, vocab, max_cols,
                                   max_half_cols, max_rows, max_logit_rows,
                                   max_context));
  }
  /// Per-session cache bytes for per-layer K row widths (KeyWidths).
  /// Every layer is sized in `format` (KvCacheLayerFormat; KV-09
  /// quantized the global layers' two stores too).
  [[nodiscard]] static std::size_t CacheBytes(
      const Config& config, std::uint32_t max_context, std::uint32_t ring,
      const std::vector<std::uint32_t>& key_widths, std::uint32_t vocab,
      std::size_t draft_table_bytes, KvCacheFormat format);
  /// Values per K cache row: the whole K, or only the rotated dims where one
  /// projection feeds K and V (K = rope(k_norm * V)).
  [[nodiscard]] static std::vector<std::uint32_t> KeyWidths(
      const DeviceModel& model);

  [[nodiscard]] std::unique_ptr<KvCache> CreateCache(
      std::uint32_t max_context, std::string* error_msg = nullptr) const;

  /// Evaluates `tokens` at positions [first_position, +tokens.size()) and
  /// writes softcapped logits of `logit_rows` (indices into `tokens`, in
  /// order) to the device logits buffer. Every earlier position must already
  /// be in `cache`.
  /// `images` (ordered, disjoint, inside `tokens`) replace those rows' inputs.
  /// `siblings`: see Segment.
  void Forward(KvCache& cache, std::span<const std::int32_t> tokens,
               std::uint32_t first_position,
               std::span<const std::uint32_t> logit_rows,
               std::span<const ImageRows> images = {},
               std::uint32_t siblings = 0);

  /// Consecutive rows of one session in a batched forward. The last
  /// `siblings` rows are alternatives to the drafts at depths 1..siblings:
  /// sibling i sits at position first_position + 1 + i, attends what the
  /// chain's draft there attends, and keeps its K/V at the spare key
  /// first_position + rows - siblings + i (MoveKey commits it).
  struct Segment {
    KvCache* cache;
    std::uint32_t first_position;
    std::uint32_t rows;
    std::uint32_t siblings{0};
  };
  /// Forward over several sessions' rows (`tokens` holds the segments' rows
  /// in order; logit and hidden rows index that concatenation). Row-wise work
  /// runs once for all rows, attention and cache writes per segment, so each
  /// row computes what its session's own forward of the same width would.
  void Forward(std::span<const Segment> segments,
               std::span<const std::int32_t> tokens,
               std::span<const std::uint32_t> logit_rows,
               std::span<const ImageRows> images = {});

  /// Keeps hidden row `row` of the last Forward as the cache's frontier
  /// state for drafting.
  void CommitHidden(KvCache& cache, std::uint32_t row);
  /// Argmax token id per row of the last Forward's `rows` logit rows.
  [[nodiscard]] std::span<const std::uint32_t> ReadArgmax(
      std::size_t rows) const;
  /// Keeps logit row `row` of the last Forward in cache.logits.
  void CommitLogits(KvCache& cache, std::uint32_t row);
  /// Copies cache.logits to `out`.
  void CopyCacheLogits(const KvCache& cache, std::vector<float>* out) const;
  /// Copies row `row` of the last forward to stash slot `slot` of
  /// cache.ahead_hidden (< kSplitRows), and a slot back to cache.hidden.
  void StashHidden(KvCache& cache, std::uint32_t row, std::uint32_t slot);
  void AdoptStashedHidden(KvCache& cache, std::uint32_t slot);
  /// Moves every layer's K/V of key `from` to key `to`: an accepted
  /// sibling's spare key into its position.
  void MoveKey(KvCache& cache, std::uint32_t from, std::uint32_t to);
  /// Enqueues device copies (CopyRun's alignment) as one launch.
  void CopyRuns(std::span<const CopyRun> runs);

  /// Drafts up to `steps` tokens with the MTP drafter after `token` at
  /// position `position` (the committed frontier), reading the target's KV
  /// strictly before it and the cache's frontier hidden state. Each step
  /// hands the drafter's top-64 logits to `propose` and embeds the token it
  /// returns; `drafts` ends where it returns nothing or a last token.
  void DraftChain(KvCache& cache, std::int32_t token, std::uint32_t position,
                  std::uint32_t steps, std::vector<std::int32_t>* drafts,
                  const DraftProposer& propose, DraftHead head);

  /// Copies the drafter head rows of `tokens` into table rows
  /// [first, first + tokens.size()) of the cache's draft table.
  void LoadDraftTable(KvCache& cache, std::uint32_t first,
                      std::span<const std::int32_t> tokens);
  /// Bytes of a cache's draft table (0 when the head is not ordered).
  [[nodiscard]] std::size_t draft_table_bytes() const noexcept;

  /// One session's chain in DraftChains.
  struct DraftJob {
    KvCache* cache;
    std::int32_t token;
    std::uint32_t position;
    std::uint32_t steps;
    DraftProposer propose;
    std::vector<std::int32_t>* drafts;
    DraftHead head;
  };
  /// DraftChain for up to kMaxDraftSessions sessions at once: every step is
  /// one drafter forward over all chains still running (each attending its
  /// own session's KV) and one host wait, then each job's proposer decides
  /// its row, in job order.
  void DraftChains(std::span<DraftJob> jobs);

  /// Receives, after each layer of every Forward, that layer's residual rows
  /// ([count][hidden] on the device, ready once `stream` reaches this point):
  /// the target features a DFlash drafter reads. Unset in serving.
  using TapSink = std::function<void(std::uint32_t layer, const float* rows,
                                     std::uint32_t count, hipStream_t stream)>;
  void SetTapSink(TapSink sink) { tap_sink_ = std::move(sink); }

  /// PLE telemetry counters (F16-030): gathers, projections (batched
  /// vs chunked) and per-layer injections over every Forward.
  [[nodiscard]] const PleTelemetry& ple_telemetry() const noexcept {
    return ple_telemetry_;
  }
  /// Graph-decode telemetry (F16-054): captures, replays,
  /// recaptures and loud fallbacks of the HIP-graph decode path.
  [[nodiscard]] const GraphTelemetry& graph_telemetry() const noexcept {
    return graph_telemetry_;
  }
  [[nodiscard]] bool graph_decode_enabled() const noexcept {
    return graph_enabled_;
  }
  /// Told before every call that writes a session's rows or frontier state
  /// (component cache); null otherwise.
  void SetFences(ContinuationFences* fences) noexcept { fences_ = fences; }
  [[nodiscard]] ContinuationFences* fences() const noexcept { return fences_; }

  /// Copies the logits of the last Forward to the host, [rows][vocab].
  [[nodiscard]] std::span<const float> ReadLogits(std::size_t rows) const;
  /// LogitCandidates of the last Forward's logit rows, on the host: row r's
  /// top logits and the logits of the extra tokens.
  struct Candidates {
    std::span<const std::uint32_t> counts;
    std::span<const sampling::LogitCandidate> data;
    std::uint32_t top{0};
    std::uint32_t stride{0};
    /// Whether Top(r) holds row r's top logits; else it needs its full row.
    [[nodiscard]] bool Complete(std::size_t r) const noexcept {
      return counts[r] != kCandidateOverflow;
    }
    [[nodiscard]] std::span<const sampling::LogitCandidate> Top(
        std::size_t r) const {
      return data.subspan(r * stride, counts[r]);
    }
    [[nodiscard]] std::span<const sampling::LogitCandidate> Extra(
        std::size_t r) const {
      return data.subspan(r * stride + top, stride - top);
    }
  };
  /// The kCandidateTop + extra.size() largest logits of each of the first
  /// `rows` logit rows (at most kSplitRows) and the logits of `extra` (at
  /// most kMaxCandidateExtra tokens). Valid until the next call.
  [[nodiscard]] bool CanReadCandidates() const noexcept {
    return candidate_scratch_ != nullptr;
  }
  [[nodiscard]] Candidates ReadCandidates(
      std::size_t rows, std::span<const std::uint32_t> extra) const;
  /// F16-116: one row's device-side log-partition (LogitLogPartition).
  struct LogPartitions {
    std::span<const double> values;
    std::span<const std::uint32_t> flags;
  };
  /// The last Forward's first `rows` logit rows' log-partitions:
  /// 8 B value + 4 B flags per row D2H, against ReadLogits' rows x vocab
  /// x 4 B. Throws, with CollectLogprobs' messages, when a row carries a
  /// NaN/+Inf logit or no finite logit. Valid until the next call.
  [[nodiscard]] LogPartitions ReadLogPartitions(std::size_t rows) const;
  void CopyLogits(std::size_t rows, std::vector<float>* out) const;
  /// Post-norm hidden rows of the last Forward, [tokens][hidden].
  [[nodiscard]] const float* hidden() const noexcept { return h_; }
  [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }
  [[nodiscard]] std::uint32_t max_rows() const noexcept { return max_rows_; }
  [[nodiscard]] std::uint32_t ring() const noexcept { return ring_; }
  [[nodiscard]] KvCacheFormat kv_format() const noexcept { return kv_format_; }
  /// F16-LOOP-01: configured recurrent-depth passes (1 = stock) and the
  /// LoopCD weight this executor was built with.
  [[nodiscard]] std::uint32_t loop_passes() const noexcept {
    return loop_passes_;
  }
  [[nodiscard]] double loop_omega() const noexcept { return loop_omega_; }
  [[nodiscard]] const std::vector<std::uint32_t>& key_widths() const noexcept {
    return key_widths_;
  }
  [[nodiscard]] const DeviceModel& model() const noexcept { return model_; }

private:
  /// The eager forward body (the pre-F16-054 Forward(segments)).
  void ForwardEager(std::span<const Segment> segments,
                    std::span<const std::int32_t> tokens,
                    std::span<const std::uint32_t> logit_rows,
                    std::span<const ImageRows> images);
  /// F16-054 graph path for one decode-shaped forward. Returns true
  /// when the step ran as a captured graph (capture or replay); on
  /// any ineligibility or capture failure it counts a loud fallback
  /// in graph_telemetry_ and returns false, leaving the caller to
  /// run ForwardEager. Never throws for a graph-API failure.
  bool TryGraphForward(std::span<const Segment> segments,
                       std::span<const std::int32_t> tokens,
                       std::span<const std::uint32_t> logit_rows);
  void ReleaseGraph() noexcept;
  /// Tells fences_ that queued work is about to write `cache`.
  void BeforeMutation(KvCache& cache);
  /// y[rows][w.rows] = x[rows][w.cols] * W^T; `xq` is x staged for the
  /// prefill GEMMs when rows exceed the small-batch limit (Quantize).
  /// `packed` says `wmma_` already holds `x`'s WMMA activation pack.
  void Project(const DeviceTensor& w, const float* x, const void* xq,
               std::uint32_t rows, float* y, bool packed = false);
  /// Whether Project reads `w` at `rows` with the WMMA kernel.
  [[nodiscard]] bool WmmaProjection(const DeviceTensor& w,
                                    std::uint32_t rows) const;
  /// The WMMA pack a producer of Project(w, rows)'s input fills (null when
  /// that projection takes another kernel).
  [[nodiscard]] WmmaPackOut PackFor(const DeviceTensor& w,
                                    std::uint32_t rows) const;
  /// Project for drafter weights, which need not round like any other width.
  void ProjectDraft(const DeviceTensor& w, const float* x, std::uint32_t rows,
                    float* y);
  /// Project for binary16 weights: the batch-invariant small-batch GEMV up
  /// to kSplitRows rows, the binary16 WMMA GEMM past that.
  void ProjectHalf(const DeviceTensor& w, const float* x, const void* xq,
                   std::uint32_t rows, float* y);
  /// Stages x for the prefill GEMMs: the tiled Q8_1 encoding, or binary16
  /// rows on models whose prefill runs with binary16 activations
  /// (half_prefill_). Returns null at small-batch widths.
  const void* Quantize(const float* x, std::uint32_t rows, std::uint32_t cols);
  /// Routed experts of layer `l` for the n rows of the attention residual
  /// x_ and their expert input moe_h_: routing weights in moe_weights_,
  /// every slot's output in moe_out_ (mixed by MoeFinish).
  void Experts(const DeviceLayer& l, std::uint32_t n, hipStream_t stream);
  /// Prefill route of Experts: binary16 expert GEMMs over rows compacted
  /// by expert. Returns false when a weight format lacks that route.
  bool PrefillExperts(const DeviceLayer& l, std::uint32_t n,
                      hipStream_t stream);
  [[nodiscard]] bool DerivedKeys(std::uint32_t layer) const;
  /// Marks `att` as a derived-key layer.
  void DeriveKeys(AttentionArgs& att, std::uint32_t layer) const;

  const DeviceModel& model_;
  std::uint32_t max_rows_;
  std::uint32_t max_logit_rows_;
  TapSink tap_sink_;
  std::uint32_t max_context_;
  std::uint32_t ring_;
  std::vector<std::uint32_t> key_widths_;
  KvCacheFormat kv_format_{KvCacheFormat::kF16};
  hipStream_t stream_{nullptr};
  ContinuationFences* fences_{nullptr};
  std::vector<ContinuationHooks*> writers_;
  /// Experts beside the dense MLP at grouped widths (MoE models).
  hipStream_t expert_stream_{nullptr};
  hipEvent_t expert_fork_{nullptr};
  hipEvent_t expert_join_{nullptr};
  hipblasHandle_t blas_{nullptr};  ///< Prefill router logits
  void* scratch_{nullptr};
  std::int32_t* tokens_{nullptr};
  std::uint32_t* logit_index_{nullptr};
  /// Per-row sliding-attention key ends of a forward with images.
  std::uint32_t* key_ends_{nullptr};
  std::vector<std::uint32_t> key_ends_host_;
  CopyRun* copy_runs_{nullptr};  ///< CopyRuns descriptors
  std::size_t copy_runs_capacity_{0};
  float* x_{nullptr};
  float* h_{nullptr};
  // F16-LOOP-01 recurrent depth: passes over the middle-third block
  // (1 = stock path, untouched) and the LoopCD weight. loop_snapshot_
  // is a dedicated [max_rows][hidden] FP32 buffer (allocated only when
  // loop_passes_ > 1) holding the residual stream at block exit after
  // pass 1, for the LoopCD intervention after the final pass. It is
  // NOT carved from the F16-120 arena: the arena plan is the filed
  // exact peak of the stock forward, and the loop is an opt-in extra.
  std::uint32_t loop_passes_{1};
  double loop_omega_{0.0};
  float* loop_snapshot_{nullptr};
  float* q_{nullptr};
  float* k_{nullptr};
  float* v_{nullptr};
  float* attn_{nullptr};
  float* o_{nullptr};
  float* gate_{nullptr};
  float* up_{nullptr};
  float* act_{nullptr};  ///< GeGLU rows of a fused gate/up projection
  // PLE scratch (F16-023; present on per-layer-embedding models only):
  // the gathered table rows, the built per-layer inputs and the
  // projection scratch of hip/ple_proj.hpp, each [max_rows][ple_total].
  PleTelemetry ple_telemetry_;
  // Graph decode state (F16-054): a bounded cache of captured exec
  // graphs, keyed by (cache, first_position, logit-row shape). The
  // split-attention grid (census break B1) and every position-
  // bearing kernel argument are functions of the position, so a
  // graph is valid only at its captured position; positions fall
  // into depth buckets of kGraphBucketDepth, and a capture is
  // bucketed by its position's bucket. The token itself is NOT
  // part of the key: it is device data (staged through
  // graph_token_host_, a pinned buffer whose address the captured
  // H2D memcpy node holds), so a replay evaluates whatever token
  // is staged at the captured position against the cache's current
  // contents -- exactly what an eager Forward of that token at
  // that position computes. Entries for one cache only; a forward
  // on a different cache releases them all. LRU eviction at
  // kMaxGraphEntries bounds the host-side graph objects.
  struct GraphEntry {
    hipGraph_t graph{nullptr};
    hipGraphExec_t exec{nullptr};
    std::uint32_t position{0};
    // F16-109: the verify bucket shape. rows == 1 is the F16-054
    // decode bucket; rows in [2, kMaxGraphStagedTokens] is a verify
    // bucket (fixed shape per draft length: rows = 1 + drafts +
    // copies + siblings at capture). siblings rides in the key
    // because sibling rows attend spare keys -- a function of
    // (position, rows, siblings), all frozen at capture.
    std::uint32_t rows{1};
    std::uint32_t siblings{0};
    std::vector<std::uint32_t> logit_rows;
    std::uint64_t last_used{0};
  };
  static constexpr std::size_t kMaxGraphEntries = 128;
  GraphTelemetry graph_telemetry_;
  bool graph_enabled_{false};
  /// F16-109: widest staged forward = widest verify bucket
  /// (1 + kMaxDraftTokens rows); the F16-054 decode step stages 1.
  static constexpr std::size_t kMaxGraphStagedTokens = 16;  // 1 + 15
  std::int32_t* graph_token_host_{nullptr};  ///< pinned, staged tokens
  std::vector<GraphEntry> graph_entries_;
  const KvCache* graph_entries_cache_{nullptr};
  std::uint64_t graph_clock_{0};
  float* ple_raw_{nullptr};
  float* ple_in_{nullptr};
  float* ple_scratch_{nullptr};
  void* ple_half_{nullptr};  // F16-024 batched-prefill narrowed x0 rows.
  float* hsel_{nullptr};
  float* logits_{nullptr};
  float* partials_{nullptr};
  std::uint32_t* attn_epi_sync_{nullptr};  ///< F16-055 epilogue block counter
  void* q8_{nullptr};
  /// Activation pack and partial sums of the WMMA projections.
  void* wmma_{nullptr};
  /// Prefill activations as binary16 (Q8_1 costs this model's accuracy),
  /// written by the kernels producing them: each projection input in x_half_,
  /// the expert input, read after the dense MLP, in moe_x_half_.
  bool half_prefill_{false};
  void* x_half_{nullptr};
  void* moe_x_half_{nullptr};
  // Routed expert scratch (present on mixture-of-experts models).
  float* moe_h_{nullptr};  ///< Expert input rows
  float* moe_logits_{nullptr};
  std::int32_t* moe_ids_{nullptr};
  float* moe_weights_{nullptr};
  std::int32_t* moe_groups_{nullptr};
  void* moe_gu_{nullptr};   ///< gate/up rows: FP32, or binary16 in prefill
  void* moe_act_{nullptr};  ///< GeGLU rows: FP32, or binary16 in prefill
  float* moe_out_{nullptr};
  std::uint32_t* moe_counts_{nullptr};
  std::uint32_t* moe_sync_{nullptr};  ///< One-launch routing's block counter
  std::int32_t* moe_bounds_{nullptr};
  std::int32_t* moe_cursors_{nullptr};
  std::int32_t* moe_rows_token_{nullptr};
  std::int32_t* moe_rows_slot_{nullptr};
  std::int32_t* moe_tiles_{nullptr};
  // Drafter scratch (present with an MTP drafter).
  std::uint32_t* draft_tokens_{nullptr};
  float* draft_embed_{nullptr};
  float* draft_concat_{nullptr};
  float* draft_x_{nullptr};
  float* draft_h_{nullptr};
  float* draft_q_{nullptr};
  float* draft_attn_{nullptr};
  float* draft_o_{nullptr};
  float* draft_gate_{nullptr};
  float* draft_up_{nullptr};
  float* draft_act_{nullptr};
  float* draft_logits_{nullptr};
  float* draft_next_{nullptr};
  std::uint32_t* draft_candidates_{nullptr};
  std::uint32_t* draft_candidate_scratch_{nullptr};
  MtpCandidateLogits* draft_candidates_host_{nullptr};
  std::uint32_t* argmax_host_{nullptr};
  mutable std::vector<float> logits_host_;
  /// ReadCandidates: workspace, then per-row counts (padded to 256 bytes)
  /// and candidates, which one copy brings to the host.
  void* candidate_scratch_{nullptr};
  CandidateWork candidate_work_{};
  std::uint8_t* candidate_out_{nullptr};
  std::uint32_t* candidate_extra_{nullptr};
  mutable std::vector<std::uint8_t> candidate_host_;
  mutable std::vector<std::uint32_t> candidate_extra_host_;
  /// ReadLogPartitions: device outputs and their pinned host mirrors.
  double* logpartition_out_{nullptr};
  std::uint32_t* logpartition_flags_{nullptr};
  mutable std::vector<double> logpartition_host_;
  mutable std::vector<std::uint32_t> logpartition_flags_host_;
};

/// Longest draft chain one cycle may request; verification then carries
/// kMaxDraftTokens + 1 rows, within the batch-invariant projection width.
inline constexpr std::uint32_t kMaxDraftTokens = 15;
/// Sessions whose drafter chains share one forward per step.
inline constexpr std::uint32_t kMaxDraftSessions = 8;

/// Ring slots for sliding layers given the largest forward.
[[nodiscard]] std::uint32_t RingSlots(const Config& config,
                                      std::uint32_t max_rows) noexcept;

}  // namespace gufo::models::gemma4::rocm

#endif  // GUFO_MODELS_GEMMA4_KERNELS_ROCM_EXECUTOR_HPP_
