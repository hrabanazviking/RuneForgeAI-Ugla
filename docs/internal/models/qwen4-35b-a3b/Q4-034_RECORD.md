# Q4-034 PLE arrangement — blk.1-only ple_* and the one-entry ple.layers

**PROVEN — December 18, 2026, gfx1151 (purpleraider).** Config-driven single-layer PLE is demonstrated end-to-end on the real Heretic file: `qwen4exp.ple.layers` = [1] parses to the scalar `ple_layer` = 1, binding is fatal-gated to blk.1 only, and the forward pass gathered 80 PLE rows (rows = 80, dedup = 0, cache_hits = 0, disk_reads = 80; 80 = 0 + 0 + 80) on the fixed prompt {760, 6511, 314, 9338, 369}, producing argmax 11751 with top-1 logit 16.8598. Emptying that one array on the otherwise identical file (header-rebuilt `heretic-nople.gguf`, §4.3/§5.2) yields `ple_layer` = -1, all counters zero, argmax 2894, and a wholly different output distribution (n = 248,320 per dump; max_abs_delta = 15.2935, RMSE = 3.09120, mean_abs_delta = 2.45535, exactly_equal_count = 0, top-5 overlap = 0; PLE-on top-1 id 11751 falls to rank 2719 in PLE-off, value 16.8598 → 4.49870). The gated + conv PLE injection at blk.1 therefore materially changes the output distribution. Neighbour battery: 19/19 passed, EXIT = 0 (§6). What this gate does NOT claim: no claim about training correctness of the PLE semantics; no multi-layer PLE — rejected by construction (config carries exactly one `ple_layer` scalar and fails on >1 entry, §2.1); and the FP32-reference direction leg (Leg 3, §4.4) was not run — the A/B + counters are the proof.

Decision rule (stated before the proof runs, applied to the landed numbers): PROVEN iff PLE-on shows ple_layer==1, counter rows==80 with rows==dedup+cache_hits+disk_reads, argmax==11751, AND PLE-off shows ple_layer==-1, all counters zero, and materially divergent logits; anything else is a GAP verdict naming the precise failing leg.

> FINAL RECORD — assembled December 18, 2026, from the completed findings (W1–W15) and the primary logs in this bench directory. Sections 1–4 are from findings; §§5–7 are filled only from the primary logs named in each section. Every factual claim traces to a bench-dir file (source note per section); anything not established is labelled unproven. Record numbers are rounded to 6 significant digits per findings-w5-bench.md §7; full precision lives in the logs.

Model: `/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf`. Fork worktree: `~/src/gufo-q4-034`, branch `yrsa/q4-034-ple-arrangement`, base/HEAD `34c8b15316269e2eb88fa78d2863176887f2b9c8` (34c8b153). Upstream pin: `3a21d3c3d14bad64860834fca31e5bd2a192bcd1`. What this gate covers: PLE use in the forward pass on the real Heretic file — the leg Q4-033 explicitly left to a later slice ("Later Phase 4 slices own PLE use in the forward pass"). What it does not cover is listed under Evidence and limits.

## 1. The file's arrangement

The Heretic GGUF is architecture `qwen4exp`, GGUF version 3, with 882 tensors, 70 KV entries, and `qwen4exp.block_count` = 40 (blocks 0..39). Its PLE arrangement is a single early block, not a spread across layers: the metadata declares exactly one PLE layer, and exactly one block carries PLE tensors.

### 1.1 Metadata — ple.layers and the nine qwen4exp.ple.* keys

`qwen4exp.ple.layers` (GGUF type 9, array) = **[1]**.

All metadata keys containing 'ple' — exactly 9, all under `qwen4exp.ple.` (searched over all non-tokenizer keys; n_kv=70 total):

| Key | GGUF type | Value |
|---|---|---|
| qwen4exp.ple.layers | 9 (array) | [1] |
| qwen4exp.ple.ngram_size | 4 | 3 |
| qwen4exp.ple.heads_per_ngram | 4 | 8 |
| qwen4exp.ple.conv_kernel | 4 | 4 |
| qwen4exp.ple.eos_token_id | 4 | 248044 |
| qwen4exp.ple.image_token_id | 4 | 248056 |
| qwen4exp.ple.layer_multipliers | 9 (array) | [23703573157769, 20109073645365, 8052911324071] |
| qwen4exp.ple.head_offsets | 9 (array) | [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747] (16 entries) |
| qwen4exp.ple.head_vocab_sizes | 9 (array) | [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339] (16 entries) |

PLE-adjacent key that does not contain the substring 'ple' but is part of the per-layer-input arrangement: `qwen4exp.embedding_length_per_layer_input` = 128 (type 4). 128 matches the first dim of `per_layer_token_embd.weight` below.

Derived in the findings, not stored as such: ple_heads = (ngram_size - 1) * heads_per_ngram = (3 - 1) * 8 = 16, matching the 16 head_offsets / head_vocab_sizes entries.

### 1.2 Tensors — 6 blk.1 ple_* tensors plus the shared table

The inspector's PLE filter (tensor names containing any of `ple`, `per_layer`, `ngram`, `engram`) found 7 PLE-related tensors total. Shapes are verbatim from the GGUF tensor header, in the order the inspect script unpacks them (GGUF stores dimensions in reverse / row-major-transposed order vs. a logical [out, in] reading); they are not reinterpreted here.

| Tensor name | Shape (dims, verbatim) | Dtype | rel_off | abs_off |
|---|---|---|---|---|
| blk.1.ple_conv1d.weight | (4, 8192) | BF16 (30) | 24668500736 | 24679505888 |
| blk.1.ple_key.weight | (2048, 8192) | Q8_0 (8) | 24668566272 | 24679571424 |
| blk.1.ple_norm_conv.weight | (8192,) | F32 (0) | 24686392064 | 24697397216 |
| blk.1.ple_norm_key.weight | (8192,) | F32 (0) | 24686424832 | 24697429984 |
| blk.1.ple_norm_query.weight | (8192,) | F32 (0) | 24686457600 | 24697462752 |
| blk.1.ple_value.weight | (2048, 2048) | Q8_0 (8) | 24686490368 | 24697495520 |

| Tensor name | Shape (dims, verbatim) | Dtype | rel_off | abs_off |
|---|---|---|---|---|
| per_layer_token_embd.weight | (128, 160003584) | Q8_0 (8) | 548765696 | 559770848 |

Confirmed: **only blk.1** carries ple_* tensors — 1 of 40 blocks. The block summary covers all 40 blocks; every block except blk.1 reports `ple_tensors=[]`. blk.1 has 27 tensors total, of which the 6 above are ple_*; all other blocks have 21 tensors (24 for full-attention blocks 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 — the every-4th pattern matching `qwen4exp.full_attention_interval`=4), and none of them carry any ple_* tensor. This agrees exactly with the metadata: `ple.layers = [1]`.

`per_layer_token_embd.weight` is a global (non-block) tensor, listed among the 6 non-block tensors in the file — a single shared embedding table, not 40 per-block copies. Arithmetic on the log values only (W1): sum(head_vocab_sizes) = 160003086, and last head_offset + last head_vocab_size = 150002747 + 10000339 = 160003086, while this tensor's second dim is 160003584 — a difference of 498, whose composition is NOT established by the W1 log and is not asserted here. (Q4-033's record, via W5, describes the same 498 as additional file rows beyond the 16 head ranges covering 160,003,086 rows.)

Notable: there is NO `blk.*.ple_query.weight` tensor anywhere in the file. blk.1 carries ple_key and ple_value weights and three norms (norm_conv, norm_key, norm_query), but no stored query projection; the inspector's name filter over all 882 tensors found only the 7 listed. Any implementation expecting a stored query projection for PLE will not find one in this GGUF — see §2.2 for how the engine instead derives the query from the residual.

Fresh re-run in W1: `python3 inspect_gguf_ple.py` output captured to `w1_gguf_full.log` was byte-identical to the pre-existing `gguf_ple.log` (diff clean), so the earlier log was not stale or truncated.

*Source: findings-w1-gguf.md (all of §1). File size on disk 56G, tensor data start offset 11005152 (align=32), GGUF magic/version/n_tensors/n_kv — same source.*

## 2. The engine's expectation and handling

### 2.1 Load path — config.cpp scalar ple_layer, IsPleLayer, fatal binding, silent device-side no-ops

**Parsing and storage (config.cpp).** The metadata key is `qwen4exp.ple.layers` (prefix `qwen4exp.` built in config.cpp:99-102, suffix at config.cpp:191: `r.U64Array(key("ple.layers"), false)`). The second argument `false` means NOT required: `Reader::U64Array` (config.cpp:60-67) returns an empty vector and does not Fail when the metadata is absent — no ple.layers key = no PLE, silently legal.

- More than one entry: config.cpp:192-194 — `if (layers.size() > 1) r.Fail("ple.layers: only one PLE layer is supported (got N entries)")`. Fail sets ok=false (config.cpp:33-38) and `FromGguf` returns nullopt at config.cpp:237-240 — load aborts. This is the only multi-entry check; there is no truncation or first-wins.
- Exactly one entry: config.cpp:195-200 — bounds-check `layers[0] >= c.num_layers` -> Fail `PLE layer lies outside the trunk` + return nullopt; else stored as ONE scalar: `c.ple_layer = (int32_t)layers[0]` (config.cpp:200). The array itself is discarded; no per-layer list is kept anywhere.
- Storage: Config struct, config.hpp:108-119 — `int32_t ple_layer{-1}` (-1 when the artifact carries no PLE), plus scalars ple_ngram_size, ple_heads_per_ngram, ple_heads, ple_head_dim, ple_conv_kernel, ple_eos_token, and fixed arrays ple_multipliers[kMaxPleNgram=3], ple_head_offsets/ple_head_vocab[kMaxPleHeads=16], ple_rows. Constants config.hpp:62-63.
- Only when size==1 are the companion keys read (all REQUIRED, default required=true): ple.ngram_size, ple.heads_per_ngram, ple.conv_kernel, ple.eos_token_id (config.cpp:201-204), ple_head_dim from the differently-named key `embedding_length_per_layer_input` (config.cpp:205), then ple.layer_multipliers / ple.head_offsets / ple.head_vocab_sizes (config.cpp:213-215).
- Geometry validation in that block: ngram in [2,kMaxPleNgram], heads_per_ngram !=0 and bounded, head_dim/conv !=0, else Fail `unsupported PLE n-gram geometry` (config.cpp:206-210); ple_heads=(ngram-1)*heads_per_ngram (config.cpp:212); multiplier count must == ngram_size and offsets/vocab counts must == ple_heads, else Fail `PLE hash tables must match the head count` (config.cpp:216-218); per-head vocab!=0 and offset+vocab fits u32, else Fail `PLE head range does not fit a 32-bit row index` (config.cpp:223-226); ple_rows = max(offset+vocab) (config.cpp:230).
- Re-validated for ANY format in `Config::Validated` (config.cpp:243-276): same trunk/geometry/row-count checks, incl. `ple_rows != rows` -> Fail `PLE row count does not match its head ranges` (config.cpp:272-274). Kernel shared-geometry gate: if ple_layer>=0 then ngram==3, heads_per_ngram==8, conv_kernel==4 required (config.cpp:308-310, named mismatches 355-360).

**The recording structure and its predicate.** The primary record of 'layer L has PLE' is the single scalar `Config::ple_layer` (config.hpp:109), populated only at config.cpp:200 from ple.layers[0]; default -1 = none. Predicate: `Config::IsPleLayer(layer)` (config.hpp:154-156): `ple_layer >= 0 && layer == (uint32_t)ple_layer` — equality against the one scalar, structurally incapable of representing two PLE layers. Per-layer host record: LayerWeights ple_* TensorRefs (weights.hpp:117-123), populated only for the matching layer; all other layers default-empty. There is NO per-layer has_ple bool. Population site: `ModelWeights::Bind` loop, weights.cpp:343-347 — for il in [0,num_layers): `b.Layer(c, il, c.IsLinearLayer(il), c.IsPleLayer(il), false)`. MTP draft explicitly has none: `MtpWeights::Bind` calls Layer(..., linear=false, ple=false, nextn=true) (weights.cpp:372).

**Tensor binding — fatal on the PLE layer.** Host binder `Binder::Layer`, weights.cpp:240-252, ONLY inside `if (ple)`. Prefix p = `blk.<il>.` (weights.cpp:169):

| Tensor name | Field (weights.hpp) | Shape (cols x rows) | Types |
|---|---|---|---|
| blk.<il>.ple_key.weight | ple_key [ple_dim -> hc_dim], weights.hpp:118 | PleEmbeddingDim() x HcDim() | dense = Q8_0,Q5_K,Q6_K,BF16,F16,F32 (weights.cpp:172-173) |
| blk.<il>.ple_value.weight | ple_value, weights.hpp:119 | PleEmbeddingDim() x hidden | dense |
| blk.<il>.ple_norm_key.weight | ple_norm_key, weights.hpp:120 | HcDim() x 1 | F32 only |
| blk.<il>.ple_norm_query.weight | ple_norm_query, weights.hpp:121 | HcDim() x 1 | F32 only |
| blk.<il>.ple_norm_conv.weight | ple_norm_conv, weights.hpp:122 | HcDim() x 1 | F32 only |
| blk.<il>.ple_conv1d.weight | ple_conv1d, weights.hpp:123 | ple_conv_kernel x HcDim() | F32,F16,BF16 |

ple_dim = PleEmbeddingDim() = ple_heads * ple_head_dim (config.hpp:143-145). Failure is FATAL, never warned/silent: `Binder::Get` default required=true (weights.cpp:59-61); missing tensor -> Fail(`missing tensor <name>`); wrong shape -> Fail; wrong/unknown type -> Fail; payload past shard -> Fail `is truncated`. Any Fail flips Binder::ok, and `ModelWeights::Bind` returns nullopt at weights.cpp:348-350.

Global table, separately — weights.cpp:328-342, only `if (c.ple_layer >= 0)`: looks up literal `per_layer_token_embd.weight`; rows taken from file dims[1] (converter may pad beyond hashed range, comment weights.cpp:329-330); `rows < c.ple_rows` -> Fail `per_layer_token_embd.weight is missing or too short` (FATAL); else Get(..., ple_head_dim, rows, 1, {IQ4_NL,Q8_0,BF16}). Stored in ModelWeights::ple_table (weights.hpp:154; read from disk only — NOT uploaded to device). Engine then opens it: engine.cpp:222-226 — only if ple_layer>=0, `source_->Ngram(*weights_)` must succeed or Engine load returns nullptr. Implementation weight_source.cpp:77-83: `NgramTable::Open` on the ple_table shard/offset/rows/ple_head_dim/type.

**The 39 layers without ple_* tensors.** The loader EXPECTS them absent — it never tries and skips. Host: Binder::Layer's ple block is gated by the `ple` bool (weights.cpp:240); for IsPleLayer(il)==false the six names are never constructed, never looked up. Absence is not probed, not warned, not an error. If a non-PLE layer DID carry ple_* tensors in the file they would be silently IGNORED (no lookup, no orphan check found in weights.cpp). Global table likewise: if ple_layer<0, per_layer_token_embd.weight is never looked up — a present-but-undeclared table is ignored; if ple_layer>=0 it is required exactly once, globally, not per layer.

Device upload — device_model.cpp:864-869 (Uploader::Layer): UNCONDITIONALLY for every layer: d.ple_key=Projection(l.ple_key), d.ple_value=Projection(l.ple_value), d.ple_norm_key/ple_norm_query/ple_norm_conv=Copy(...), d.ple_conv1d=Widened(l.ple_conv1d) (PLE conv taps widened F16/BF16->F32 on host, comment at 317-318). Device fields exist on every DeviceLayer (device_model.hpp:116-117). No name lookup happens here — it consumes already-bound TensorRefs; a failed host bind never reaches it. The asymmetry: on empty TensorRefs each of Projection/Copy/Widened is a silent no-op returning an empty DeviceTensor (Projection device_model.cpp:216-218, Copy 237-240, Widened 319-321: `if (t.empty() || !ok ...) return {}`). No allocation, no error, no log. So non-PLE DeviceLayers simply carry empty ple_* fields.

**No hardcoded index.** No assumption that PLE lives at a specific layer index anywhere in the load path; ple_layer is data-driven from ple.layers[0]. Constraints are properties, not a value: (1) exactly one entry; (2) index < num_layers (rechecked in Validated); (3) must be a LINEAR-attention layer when require_trunk — Validated config.cpp:416-423 Fail `PLE layer must be a linear attention layer`; IsLinearLayer (config.hpp:151-153) = layer<num_layers && (layer+1)%full_attention_interval != 0 — with interval 4, indices 3,7,11,... are forbidden, the other 30 of 40 are all equally legal; (4) kernel geometry (ngram/heads/conv) fixed, index not. No `ple_layer == <constant>`, no first/last-layer assumption, no layer-0 special case in the load code.

Load-path story (W2, one paragraph): GGUF metadata ple.layers (optional) -> 0 entries: no PLE; 1 entry: Config::ple_layer + full PLE geometry, hard-validated; >1: load fails. ModelWeights::Bind then binds the global per_layer_token_embd.weight table (fatal if missing/short) and, for exactly the one IsPleLayer layer, the six required blk.<il>.ple_* tensors (any missing/misshaped/mistyped = load fails); the other 39 layers are never queried for them. Engine opens the NgramTable from the table (fatal on failure), then ROCm upload copies ple_* into that layer's DeviceLayer while empty refs no-op the rest.

*Source: findings-w2-loadpath.md (all of §2.1).*

### 2.2 Forward path — the Ple() gate, computation semantics, snapshots and continuation

**The gate.** `Ple()` is invoked for a layer iff `Config::IsPleLayer(il)` is true, i.e. iff the config carries a PLE entry (ple_layer >= 0) and the loop index equals that one configured index (config.hpp:154-156; config.hpp:108-109 comment: "PLE n-gram hash embedding, injected into one linear-attention layer"). It is not driven by per-layer tensor presence at run time, and it is not unconditional; tensor presence is a load-time consequence of the same predicate (§2.1), never consulted in the forward loop. No hard-coded PLE layer index was found anywhere in the engine.

Call sites — both paths gate on IsPleLayer(il), and the CPU reference agrees:

- Single-session pass (`Executor::ForwardBody`): executor_passes.cpp:665-668 — `if (c.IsPleLayer(il) && !Ple(l, session, n, s_.res, speculative, error_msg, embeddings_ready, checkpoints)) return false;` This is the first thing done for that layer, before `HcMix(l.hc_attn, ...)` at executor_passes.cpp:678 — PLE finishes before this layer's mixer/SSM.
- Batched pass: batch.cpp:1277-1278 — once per layer, before any session's Ple: `if (c.IsPleLayer(il) && !WaitPle(error)) return false;`; batch.cpp:1281-1282 — per session, the Ple sub-loop is skipped for every non-PLE layer and for cancelled sessions; batch.cpp:1288-1290 — segment 0 call passes /*embeddings_ready=*/true.
- Reference CPU model: reference.cpp:602 gates its `Ple(l, token, res, ...)` on `c_.IsPleLayer(il)` identically.

**What Ple() computes.** Definition: executor_layers.cpp:970-1015 (`Executor::Ple`, declared executor.hpp:932-935). Inputs: the layer's own PLE tensors, the gathered n-gram embeddings already sitting in `s_.ple_emb`, and `res` — the live hyper-connection residual stream [n][hc_dim], hc_dim = hc_count * hidden_size. Steps, in order:

1. Wait for the table read unless the caller says embeddings are ready (executor_layers.cpp:975-977); optionally kicks the next chunk's prefetch (:978-988).
2. Project the gathered embedding (:989-995): quantize `s_.ple_emb` ([n][PleEmbeddingDim()]) to a Q8 input, then two dense projections with this layer's weights: `Dense(l.ple_key, emb, s_.ple_key)` -> [n][hc_dim] and `Dense(l.ple_value, emb, s_.ple_value)` -> [n][hidden_size].
3. Norm key and query (:996-999): grouped RMSNorm of the key with `l.ple_norm_key`; grouped RMSNorm of **res itself** with `l.ple_norm_query` -> `s_.ple_query`. The residual is the query — PLE is a residual-conditioned gate, not a blind add. (This is why the file needs no stored ple_query weight: §1.2.)
4. Gate (:1000-1001, PleGate): per token, per hyper-stream s: `sc = dot(key_n[t][s], query_n[t][s]) / sqrt(hidden)`; `gate = sigmoid(sgn(sc) * sqrt(max(|sc|, 1e-6)))`; `gated[t][s][i] = value[t][i] * gate` — one scalar gate per stream, applied to the (stream-less) value row. Formula at kernels.hpp:444-449, implemented kernels_gdn.hip.cpp:16-36, mirrored in reference.cpp:174-190.
5. Norm the gated rows (:1002-1003): grouped RMSNorm with `l.ple_norm_conv` -> `s_.ple_norm`.
6. Prefill-checkpoint history prefixes (:1004-1007): for each in-pass checkpoint, HistoryPrefix(...) copies the history-as-of-that-frontier into `checkpoint->state->ple_history_` (no live advance).
7. Dilated causal depthwise conv (:1008-1011, PleConv): over the normalized rows, taps `l.ple_conv1d`, dilation = ple_ngram_size, kernel = ple_conv_kernel; pre-chunk tokens come from `session.ple_history_`; output passed through SiLU (kernels.hpp:451-461, kernels_gdn.hip.cpp:38-62,1564-1587). The same call advances `session.ple_history_` past the chunk and, when speculative, writes per-proper-prefix history snapshots (§ below).
8. Inject — the only write to the residual (:1012-1013, PleInject): `res[i] += gated[i] + conv[i]` (kernels_gdn.hip.cpp:82-89). Reference form: reference.cpp:226-228 — `res[ch] += gated[ch] + Silu(conv_out[ch])`.

**Computation semantics, precisely:** `res += gated + silu(conv)` — in the record's shorthand, **res += gated + silu(conv_out)**, added in place, elementwise, over the full hc_dim residual, before the PLE layer's own hc_attn mix / SSM mixer runs (single: executor_passes.cpp:665 then :678; batch: batch.cpp:1288-1307 then HcMixBatch at :1310). Nothing is concatenated, no stream is replaced, and the layer's ordinary mixer/FFN epilogue afterwards treats the modified res as its input. Asymmetry to keep: `gated` in the injection is the *unnormalized* gated value, while the conv branch consumes the *normalized* gated rows — both branches are summed into res. Because PLE mutates res before the mix, the preceding layer's epilogue must not pre-norm it: both paths pass `next_norm = nullptr` when the next layer is the PLE layer (batch batch.cpp:1494-1501; single executor_passes.cpp:712-716, comment :758-759). Symmetrically, the PLE layer forces the F32 residual: executor_passes.cpp:657-658 (`il+1 == num_layers || c.IsPleLayer(il)` -> EnsureRes32(n)).

Derived sizes: config.hpp:143-149 — PleEmbeddingDim() = ple_heads * ple_head_dim; PleConvHistory() = (ple_conv_kernel - 1) * ple_ngram_size.

**Layers where Ple() is NOT invoked — clean skip.** There is no shared/default/zero PLE path. Single pass: the `if` at executor_passes.cpp:665 is the whole story; a non-PLE layer falls straight through to HcMix (:678) and the identical sequence a PLE layer runs after its injection. Batch pass: batch.cpp:1281-1282 `continue`s the Ple sub-loop; WaitPle is likewise only awaited at the PLE layer (batch.cpp:1277). No other layer even can run it: non-PLE layers carry no ple_* tensors, and no PLE scratch/state is carved when ple_layer < 0. When the model has no PLE at all (ple_layer=-1), the fetch is also skipped everywhere: single executor_passes.cpp:232-240 (PleFetch only `if (c.ple_layer >= 0)`), batch batch.cpp:1202-1225 (n-gram hashing + StartRead + ple_pending_ only under the same test).

**Read pipeline.** Single pass: `Executor::Forward` calls PleFetch(session, tokens, speculative, ...) once, before the layer loop, iff ple_layer >= 0 (executor_passes.cpp:231-240). PleFetch (executor_layers.cpp:833-911) hashes this pass's n-gram rows (HashNgramRows, advancing session.ngram_; speculative passes snapshot ngram_snapshots_[i] after each proper prefix, :888-896) and starts the async disk gather into pinned host_emb_. The read overlaps all layers before the PLE layer; Ple()/WaitPle (executor_layers.cpp:913-935) is the first forced wait. A next-chunk prefetch (PrefetchPle, executor_layers.cpp:937-961) can already be in flight and is claimed by prefix match in PleFetch (:843-884). Batch pass: same shape, open-coded — hashing for all sessions at batch.cpp:1202-1214, one ngram_->StartRead + ple_pending_ = true at :1216-1225, then the per-layer WaitPle at :1277; because the batch already waited, its Ple() calls pass embeddings_ready=true (batch.cpp:1290,1302). Decode vs prefill: no separate decode PLE path exists; both go through ForwardBody's loop and the same Ple(); decode-sized passes may replay as captured graphs (see graph split below).

**Snapshots, rollback, wide segments.** State inventory (all singular, per session — not per layer): executor.hpp:249-252 — `float* ple_history_` [PleConvHistory()][hc_dim]; `RollbackRows ple_snapshots_` [max_spec-1][PleConvHistory()][hc_dim]; `NgramHistory ngram_`; `std::vector<NgramHistory> ngram_snapshots_`. ple_history_ is zeroed on reset (executor.cpp:584-587) and is the conv's only cross-pass memory: PleConv reads it for pre-chunk taps and shifts/appends it on every Ple() call (kernels_gdn.hip.cpp:1581-1586).

- Graph / split-pass interaction: executor_passes.cpp:318-347 — for graph passes the pass is split at the PLE layer: `first_layer = graph && c.ple_layer > 0 ? ple_layer : 0` (:321-322). The prefix [0, ple_layer) runs first (:326-335), then WaitPle is done once before the suffix (:346-347), and the suffix ForwardBody(..., first_layer, num_layers, ..., embeddings_ready=graph) (:336-342) lets Ple() skip its own wait. (ple_layer == 0 needs no split: the prefix is empty.) Layer-hook boundaries are likewise anchored at the PLE layer (executor_passes.cpp:398-404), and a cold PLE read forces a hook yield right after the PLE layer (executor_passes.cpp:804-812).
- Speculative rollback — ple_snapshots_: allocation in `Executor::EnsureRollback`, executor.cpp:1605-1630 — each rollback row is [all linear layers' conv+state snapshots] + [one ple block of PleConvHistory()*HcDim() iff ple_layer>=0]; rows are nulled on trim at executor.cpp:537. Fill: inside Ple(), PleConv(..., speculative ? session.ple_snapshots_ : RollbackRows{}, ...) (executor_layers.cpp:1008-1011); the wrapper writes, per proper prefix, the history as it stood after that prefix (kernels.hpp:455-457; kernels_gdn.hip.cpp:1573-1578). Non-speculative calls pass an empty RollbackRows{} and write no snapshots. Restore: executor_passes.cpp:1163-1176 — rollback copies ple_snapshots_.rows[slot] (or a wide segment's rows->ple... / start->ple_start) back into session.ple_history_ and restores session.ngram_ = session.ngram_snapshots_[keep-1] in the same step, so conv history and n-gram window rewind atomically together.
- Wide / segmented batch (batch.cpp:1291-1304): for segment s > 0 — (1) copy the live session.ple_history_ into the previous segment's save slot wide_segments_[s-1].ple_start (hipMemcpyAsync, PleConvHistory()*HcDim()*sizeof(float), DeviceToDevice, :1295-1300); (2) std::swap(session.ple_snapshots_, seg.ple) (:1301) — the segment gets its own snapshot-row set (carved in EnsureWideSegments, executor.cpp:1749-1756); (3) Ple(..., /*speculative=*/true, ..., /*embeddings_ready=*/true) (:1302) — forced speculative so PleConv writes those segment-local snapshots; (4) swap back (:1303). The live ple_history_ is NOT swapped — it threads sequentially through the segments, while snapshot ownership rotates around it. Rollback to a segment boundary uses seg.ple_start (executor_passes.cpp:1166).

**Checkpoints and continuation (save/restore across passes).** In-pass checkpoints: Ple() step 6 fills each checkpoint's ple_history_ via HistoryPrefix; that storage is carved in MakePrefillCheckpoint at executor.cpp:498-501, its byte cost counted at executor.cpp:385-386, and the checkpoint session's n-gram window is pre-advanced over the prefix at executor.cpp:458-461. Session snapshots: header carries ple_elems and the n-gram tail (executor_passes.cpp:1210,1224,1245 — SnapshotHeader::ple_elems, ngram_prev[kMaxPleNgram-1]). Continuation layout: exactly one kPleHistory component exists, emitted once after the per-layer loop iff ple_layer >= 0: continuation_layout.cpp:72-74 (PleConvHistory() * HcDim() * sizeof(float)); part enum at continuation_layout.hpp:26, and the header comment at continuation_layout.hpp:47-50 lists the "PLE n-gram tail" as part of the fixed 160-byte host metadata (kContinuationMetadataBytes, continuation_layout.hpp:51). Continuation adapter: kPleHistory maps straight to native.ple_history_ on capture/load (continuation_adapter.cpp:655-657); the n-gram window rides in metadata out at :756 (metadata.ngram = native.ngram_) and back in at :1098 (native.ngram_ = metadata.ngram). So a restored session resumes PLE with both halves of its state — conv history and hash window — intact; neither is recomputed from tokens.

**What breaks if PLE moved, or were at every layer (W3 §e, condensed).** A different single layer: mechanically the forward path would follow a moved index with no code change — every gate, carve, split and restore is expressed as IsPleLayer(il) / ple_layer >= 0 / ple_layer itself. Two hard constraints and one semantic one: (1) it must remain a linear-attention layer — config validation rejects any other placement (config.cpp:416-423); placement at layer 0 is the one degenerate case the graph split special-cases by doing nothing, which is safe because the suffix wait and Ple()'s own wait still order the read; (2) the artifact must actually carry the PLE tensors under that layer — relabelling ple.layers alone, without moving the tensors, fails at load, it does not silently run; (3) semantics: the injection is trained behaviour — the query is the residual at that depth and the projections are that layer's trained weights; running the same code at another depth would execute cleanly but compute a different function than the model was trained to compute, and nothing in the forward path detects or compensates for that. Every layer: rejected at config (config.cpp:192-194; Config has exactly one ple_layer scalar, no representation for a second), and the forward path independently assumes singularity in at least four load-bearing places — one read per pass (a single ple_pending_ flag; a second Ple() with embeddings_ready=false would fail the pass with "n-gram table read failed", with embeddings_ready=true it would re-consume the same gathered rows); one conv history per session (N injections per pass would advance it N times per token block; snapshot/rollback and continuation each serialize exactly one ple block / one kPleHistory component); one set of weights (Ple() dereferences l.ple_key etc. unconditionally, so calling it on any other layer would run on empty tensors); and norm deferral / graph split written for exactly one such boundary. Conclusion (W3): PLE-at-every-layer is not a configuration the engine degrades into — it is excluded at config load, and the state, read-pipeline and rollback designs each independently assume exactly one PLE layer.

One-paragraph story (W3): at pass start the engine hashes the tokens' n-grams and starts one async disk gather of their PLE embedding rows. Layers run normally — clean skip, no PLE work — until the loop reaches the single configured index ple_layer, where (after the one WaitPle) Ple() projects the gathered rows through that layer's ple_key/ple_value, gates the value by a signed-sqrt sigmoid of its similarity to the RMSNormed residual itself, runs the gated rows through a dilated depthwise conv over a per-session rolling history, and adds gated + silu(conv) straight into the residual — all before that layer's mixer/SSM consumes it. The conv history, its per-prefix speculative snapshots (ple_snapshots_), and the n-gram window are rewound, checkpointed, segmented and serialized as one indivisible state unit everywhere the forward path splits or rolls back.

*Source: findings-w3-forwardpath.md (all of §2.2). Supporting wiring keyed on ple_layer >= 0 (scratch carve, aliased PLE scratch with the ordering comment at executor.cpp:1174-1184, session state layout, engine surface Session::NgramRowTotals at engine.hpp:410-412) — same source.*

## 3. Provenance — inherited from the upstream pin, byte-identical PLE path

**Verdict (W6): INHERITED, with fork-modified DIAGNOSTICS only.** The one-entry ple.layers arrangement handling — accept exactly one entry, reject >1, bind that single layer's ple_* tensors / n-gram table, consume it only at c.ple_layer in load and forward — is upstream Gufo behaviour, present at pin 3a21d3c3d14bad64860834fca31e5bd2a192bcd1 and originating in upstream commit 89854393f1742ac3a30d51429f0e150ca664c8ba (Federico Izzo, upstream author, 2026-09-15, "feat(qwen38-flash-next): Qwen3.8-Flash-Next ROCm runtime..."), which adds the qwen4exp model package incl. "disk-streamed n-gram (PLE) table"; its config.cpp:191-193 already reads ple.layers and fails with "only one PLE layer is supported". It is NOT fork-added and NOT fork-changed in semantics. git merge-base --is-ancestor for 89854393 against fork HEAD returned 0 (ancestor). (For contrast: upstream commit 1f7792ba "run Flash-Next and Qwen4-35B-A3B on one shared engine" is NOT an ancestor of fork HEAD.)

**The pin's location and identity.** Pin sources exist on this machine, but NOT as a checkout under ~/src proper. Pristine pin tree: `~/src/gufo-f16-bench/qwen4/q4-001/upstream-wt/` — a git worktree of the shared repo (its .git file reads "gitdir: /home/volmarr/src/gufo-dev/.git/worktrees/upstream-wt"; that worktree's HEAD file contains exactly 3a21d3c3d14bad64860834fca31e5bd2a192bcd1). The pin is the campaign's standing reference, cited in the fork's own records (Q4-030_RECORD.md:11; Q4-032_RECORD.md:105; Q4-033_RECORD.md:7; commit 6eecd11c (Q4-014) message). No separate pin checkout exists in ~/src: every ~/src/gufo-* directory is a worktree of ~/src/gufo-dev (fork). Fork lineage: ~/src/gufo-dev/.git/config — remote origin AND remote upstream = https://github.com/gufo-org/gufo.git; remote fork = https://github.com/hrabanazviking/RuneForgeAI-Ugla.git; .git/logs/HEAD first entry — clone from https://github.com/gufo-org/gufo.git at 380394640da2f50c27a6a7f5494b04af96ddc073. docs/README.md:6 — Ugla "began as a fork of the C++ version of Gufo (the pre-0.39 line) and is its own project now"; docs/internal/FINAL_REPORT.md — upstream Gufo 0.39 line was NOT merged. No .gitmodules / submodule manifest in the fork worktree (file absent); extensions.lock lists extension names only, no upstream Gufo pin.

**Fork ports.** The fork campaign then PORTED that upstream code in slices, by its own commit messages: a73429ee44becd25d29dde5f0144420ea30010b2 (2026-12-13) Q4-009 — port qwen4exp_model CPU core (Config, Geometry, YaRN rope_scaling); 6eecd11c130e1ac6908e242f1701c2fa0db83163 (2026-12-14) Q4-014 — weights ported verbatim from upstream @ 3a21d3c3 except one include retarget; b202df7c (Q4-023) — port qwen4exp_engine executor; 29df07ce319ae9647379063f7b03df33a7a425da (2026-12-14) Q4-013 — the fork's diagnostic-wording change (below) — NOT a semantics change.

**Diff: pin (3a21d3c3, upstream-wt) vs fork (34c8b153, gufo-q4-034)** — cmp/diff over the PLE-relevant files (pin path prefix src/families/qwen/... in both trees).

IDENTICAL (byte-for-byte): qwen4exp_model/config.hpp, weights.hpp, ngram.cpp, ngram.hpp, reference.cpp, reference.hpp; qwen4exp_engine/engine.cpp, engine.hpp, rocm/executor_layers.cpp, rocm/executor_passes.cpp, rocm/device_model.cpp, rocm/batch.cpp, rocm/stages.cpp, stages.hpp. => The entire forward/load PLE path (ple_layer gating, ple_* projections in device_model, n-gram/PLE reads in batch/executor) is unchanged.

DIFFERS — every difference is diagnostic wording or an include retarget; none changes PLE acceptance, geometry, or computation:

- qwen4exp_model/config.cpp (the only substantive file): (1) line 193, the ple.layers >1 failure: pin "only one PLE layer is supported" -> fork "ple.layers: only one PLE layer is supported (got N entries)" — same condition (layers.size() > 1), same failure; (2) lines ~311-408: pin's single "unsupported qwen4exp kernel geometry" failure is expanded (Q4-013; comment in code: "the acceptance set is unchanged") into field-named mismatches — the PLE fields named carry the SAME expected values the pin enforced via shared geometry: ple_ngram_size 3, ple_heads_per_ngram 8, ple_conv_kernel 4, and ple_head_dim compared against the same Geometry table (config.hpp is identical, so the geometry values are identical); (3) "PLE layer must be a linear attention layer" -> same message plus "ple_layer=<v>: ... (full_attention_interval=<v>)" — same check. All other ple.layers logic is character-identical in both trees: size==0 => no PLE (ple_layer stays -1); size==1 => ple_layer=layers[0] (fail if >= num_layers), then the ple.ngram_size / heads_per_ngram / conv_kernel / eos_token_id / embedding_length_per_layer_input and the n-gram geometry + hash-table (layer_multipliers/head_offsets/head_vocab_sizes) validation, verbatim.
- qwen4exp_model/model_traits.cpp: same Q4-013 diagnostic expansion only; its one PLE line names ple_head_dim in the error string. No logic change.
- qwen4exp_model/weights.cpp: ONE line — hadamard_metadata.hpp include retarget (the Q4-014 note above). No PLE logic.
- qwen4exp_engine/rocm/executor.cpp: ONE line — include path rename src/platform/os/module.hpp -> src/core/platform/module.hpp. No PLE logic.
- Remaining differing files in the two directories (CMakeLists.txt x2, library.json x2, model_traits.hpp, drivers.cpp, engine_lora.cpp) contain no PLE-logic diff (grep of their diffs: only a CMake comment mentioning PLE and the same include retargets).

So: **the fork changed diagnostics only, in Q4-013** (29df07ce) — field-named error messages, acceptance set explicitly unchanged per the in-code Q4-013 comment — plus include-path retargets in Q4-014 (6eecd11c). The fork's admission test reflects exactly this: tests/families/qwen/qwen4exp_admission_test.cpp N4 requires a two-entry ple.layers to be rejected with an error naming "ple.layers" and "only one PLE layer is supported" — the upstream rule, the fork's wording.

*Source: findings-w6-pin.md (all of §3). Method there: read-only plain-text viewing + cmp/diff of on-disk trees + git log/show/merge-base (read-only).*

## 4. The proof design — bench harness A/B, counters + logits observables

### 4.1 Why a bench harness, not a repo ctest (W4 recommendation, W5 precedent)

Recommendation: a bench harness in ~/src/gufo-f16-bench/qwen4/q4-034/ on the Q4-031/Q4-032 template (probe .cpp + .cmake via CMAKE_PROJECT_TOP_LEVEL_INCLUDES DEFER, links copied from qwen4exp_engine_session_test, flock ~/src/.gufo-sr-gpu.lock, Nix gpu-test build, restore-preset script), driving the real engine on the real Heretic. Reasons (W4 §5): (1) campaign precedent is unanimous — every forward-pass / real-file behavioural proof (Q4-029, Q4-031, Q4-032, and Q4-033's own real-table leg) is a bench harness; repo real-file tests stop at load/session construction; Q4-034's charter (CODEX_TASK.md step 2) explicitly allows "repo test if it fits the campaign pattern, else a bench harness" — the forward A/B does not fit the repo pattern; (2) the A/B needs a second, doctored full GGUF copy and TWO sequential full Model::Loads (each >30 GiB resident) — baking that into the ctest neighbour battery would make the 19-test, ~121 s suite depend on a bench-dir artifact and double model loads, exactly what the env-gated, skip-as-pass repo tests are designed to avoid; (3) the harness can print/dump everything the verdict needs (counters, logit dumps as .bin for bit/RMSE comparison, generated.csv-style logs) without adding assertion plumbing to the repo; numbers land in bench logs per campaign rule; (4) a slim repo test remains possible LATER as a banked gate once the harness proves the shape — a follow-up slice decision for the coordinator, not this slice's proof.

Pattern summary behind that precedent (W4 §1): kernel/library slices are synthetic-fixture oracle tests; real-file slices are exactly four — admission, bind, load, engine_session — and NONE of them runs a forward pass. The 19-test qwen4exp battery (registration: tests/families/qwen/CMakeLists.txt, 4 `qwen4exp_*` tests, always registered + tests/families/qwen/qwen4exp/CMakeLists.txt, 15 `qwen4exp.*` tests, HIP-gated subdir) is the neighbour battery for this slice, not its proof. NOTE (W4): this fresh worktree has NO build/ directory, so `ctest -N` could not be run here; the 19-test count is derived from the CMake registration on disk and matches Q4-033_RECORD.md ("passed 19/19 in 120.88 s"). W5 confirms independently: ~/src/gufo-q4-034/build/ does NOT exist at base 34c8b153; Q4-034 must configure from scratch in the Nix dev shell; prior slices' build trees are NOT present here — do not assume q4_031_split/q4_032_generate binaries exist; rebuild the copied probe under a q4-034 target name.

Reusable roads (W5 §4, copy — do not reinvent): generation driver q4-032/generate.cpp + generate.cmake + generate.sh (target q4_032_generate; THE template for a Q4-034 PLE-on generation/logits run on the fixed prompt); split-prefill driver q4-031/split.cpp + split.cmake + run.sh + compare.py (target q4_031_split); PLE reader probe q4-033/rows.cpp + rows.cmake + rows.sh + oracle.py (target q4_033_rows; links engine_host only, no session); FP32 reference probe (in-tree) tests/families/qwen/qwen4exp/reference_probe.cpp, target qwen4_35b_a3b_reference_probe, with scorer tests/.../f32_reference.py + q4-032/grade.py (THE teacher-forcing comparator); neighbour battery q4-031/032/033 neighbours.sh (identical shape). Common pattern: bench dir per slice under ~/src/gufo-f16-bench/qwen4/q4-0NN/ containing CODEX_TASK.md, <probe>.cpp, <probe>.cmake, build.sh, <run>.sh, neighbours.sh, restore.sh, *.log, *_RECORD.md copy. Build ONLY in the Nix dev shell: `~/.nix-profile/bin/nix --extra-experimental-features 'nix-command flakes' develop --command bash -c 'cmake --preset gpu-test && cmake --build build/gpu-test --target <t> -j 8'` from ~/src/gufo-q4-034. Restore: re-run cmake --preset gpu-test without the include; verify the preset is restored before neighbours.

GPU lock discipline — CONFIRMED (W5 §5): lock file ~/src/.gufo-sr-gpu.lock exists (plain flock target, never deleted). Pattern in every GPU script: `flock "$HOME/src/.gufo-sr-gpu.lock" <command>` (blocking flock, no -n; wait, never run unlocked). Flock-held in prior slices: generation binary, FP32 reference probe (CPU probe also flock-held in Q4-029/032), split probe, and the ctest neighbour battery. Exception noted: Q4-033 rows.sh does NOT wrap its nix develop command in flock (host-side reader probe + Python oracle, no GPU session) — but its neighbour battery IS flock-held. For Q4-034: any engine/GPU run and the ctest battery MUST be flock-wrapped exactly as above; a pure host reader leg following rows.sh precedent may run unlocked, but say so in the record if relied on.

### 4.2 Observables — counters + logits (black-box only)

What does NOT exist publicly (W4 §3): no hidden-state / per-layer activation accessor on Session or Model; KeptHiddenRows() is private; Executor::CopyTrunkHidden / KeepHiddenRow are executor-internal. There is no per-layer "PLE applied" flag/counter beyond NgramRowTotals — it proves gather+counting per execution slot, not which layer consumed the rows; the layer binding is proven indirectly: Bind populates ple_* ONLY at blk.1 (bind_test) and the executor calls Ple() only under IsPleLayer. A Q4-034 proof must therefore be black-box: **counters + logits, not blk.1 activations.**

Public surface a Q4-034 harness can use (W4 §3):

1. `Session::Logits()` (engine.hpp, Session public): `std::span<const float> Logits() const noexcept` — full 248,320-wide FP32 logits of the last token, kept after Sync/Evaluate; empty span if the session is invalid. THE end-to-end observable. Q4-031 dumped it per frontier and bit-compared; Q4-032 saved it per generation step.
2. `Session::NgramRowTotals()` (engine.hpp:410-412): "PLE rows gathered by this execution slot since creation; zero without a PLE table" -> NgramTotals{rows, dedup_rows, cache_hits, disk_reads} (ngram.hpp; invariant rows == dedup+cache_hits+disk_reads). Backed by Executor::NgramRowTotals() (rocm/executor.hpp:157-158, per-slot NgramCounters). The direct PLE-activity counter: the executor hashes + gathers ple_heads=16 rows per token (rocm/batch.cpp:1202-1224 — owners = tokens x ple_heads, HashNgramRows then NgramTable::StartRead) and the forward consumes them only at the PLE layer (executor_passes.cpp:665; also batch.cpp:1277).
3. Session::Tokens(), Position(), IsValid(); Model::config() (assert config().ple_layer == 1, ple_heads == 16), VocabSize(), ResidentBytes().
4. Model-lib hooks (host, no GPU): HashNgramRows(config, history, tokens, rows) and NgramTable::Read — hand-compute the exact row IDs a prompt must gather and verify them independently (Q4-033 already proved the reader serves those rows bit-exact).
5. CPU reference road: qwen4exp_model/reference.cpp implements the same forward incl. the IsPleLayer gate at reference.cpp:602; the in-tree EXCLUDE_FROM_ALL probe reference_probe.cpp dumps FP32 logits for every prompt position (--tokens/--generate 0/--dump). Q4-029 pattern: engine top-1 == FP32-reference top-1 on all 5 positions of the fixed prompt. NOTE: reference_probe is EXCLUDE_FROM_ALL, no add_test — it is a bench/scorer tool, not one of the 19 tests (W4 §1).

### 4.3 The A/B — real Heretic vs ple.layers-emptied full copy

**There is NO existing PLE off-knob (W4 §4, plain statement).** No env var, no ModelOptions field, and no runtime/config override disables PLE. Evidence: `grep getenv` over qwen4exp_engine/ + qwen4exp_model/ + the model extension — the only env read in the whole estate is GUFO_QWEN4_GGUF / GUFO_QWEN4_CORRUPT_DIR in tests; no GUFO_*PLE*, no disable flag anywhere (`grep -i 'disable.*ple|no_ple'` = no hits). ModelOptions (engine.hpp:65-90) fields are only: max_context, mtp_model_path, dflash_model_path, max_draft_tokens, vision_model_path, decode_concurrency, rope_scaling, traits, ops — no PLE field. Config comes solely from Config::FromGguf(reader); Model::Load(path, options) offers no Config injection point.

The ONLY off-switch is in the file itself: GGUF metadata `qwen4exp.ple.layers`. In Config::FromGguf (config.cpp:191-200) the key is read as OPTIONAL (U64Array(key, false)): absent or empty array -> ple_layer stays -1 -> Bind never looks up blk.*.ple_* or per_layer_token_embd.weight (weights.cpp:240 gate, 328 gate — §2.1), engine never opens the NgramTable (engine.cpp:222 gate), and every executor PLE branch is gated on ple_layer>=0 / IsPleLayer. So a metadata-off file is a semantically clean, fully-supported no-PLE model — the engine is built to run such artifacts.

**Counterfactual A (adopted, and the file actually run): metadata-off copy — HEADER REBUILD, not an in-place patch.** As built (findings-w11-nople.md, builder `make_ple_off_v2.py`, log make-v2.log): a full copy of the Heretic GGUF whose header was rebuilt with `qwen4exp.ple.layers` emitted as an empty array, producing `heretic-nople.gguf`. Load succeeded, config().ple_layer == -1, NgramRowTotals all zero after Sync, and logits diverged materially from the PLE-on run (§5). Existing corrupt fixtures n4 (ple.layers count->2) and n5 (ple.layers[0]->3) already prove the admission side of this key; neither is runnable as a model (n4 is rejected at load; n5 names layer 3, a full-attention layer, also rejected — and both are sparse, below).

**Why the plan changed — the naive in-place patch is malformed (findings-w7-pleoff.md).** The draft design patched only the array length 1 -> 0 in place. In the real file `ple.layers` has elem_type 5 (INT32) — not u64 elements — and its u64 length field sits at offset 2392, with the single element's bytes `01 00 00 00` at 2400–2403. Zeroing only the length leaves those 4 orphan element bytes in place; a sequential GGUF walker that trusts length = 0 then reads the next key length starting at the orphan bytes and misaligns the entire KV stream. That file is quarantined as `heretic-ple-off.MALFORMED.gguf` and was never run. An inspector run against it likely caused purpleraider's 04:34 EST reboot on December 18, 2026 (memory pressure from the misread ~98.9 GB string length) — that reboot link is inference from the byte-level evidence, as W7 stated, not directly observed.

**Header-rebuild facts (findings-w11-nople.md).** All 70 KVs byte-identical and in original order except ple.layers (elem_type 5, length 0, no element bytes); tensor infos copied verbatim. Rebuilt header: 11,005,133 → 11,005,129 bytes unpadded; data offset 11,005,152 in both files — the 32-byte alignment padding absorbs the 4 removed bytes (19 → 23 bytes of padding), so the final file size equals the original 59,402,710,752 bytes exactly. It is NOT size−4: a size−4 file would place the data region at 11,005,148, which is not 32-aligned, and would misalign every tensor payload. Payload spot-verification: 3/3 sha256-identical between original and rebuilt file (blk.1.ple_value.weight; per_layer_token_embd.weight 1 MiB window; blk.5.attn_qkv_gate.weight) — verify_spot.py, findings-w11-nople.md §3(b). Inspector on the rebuilt file: ple.layers = [], n_tensors = 882, tensor data start 11,005,152, blk.1 ple_* tensors present (only the config array is empty, as intended).

Counterfactual B (second variant, not adopted as the verdict leg): zeroed-projection copy — full copy with blk.1.ple_value.weight (and/or the per_layer_token_embd.weight data) zeroed, metadata intact. Counters still gather (rows > 0) but the injected value is zero — separates "gather happened" from "projection contributed". More surgical to interpret, but the ple_key/norm/conv path must be reasoned about in the record. A is the cleaner verdict; B is a useful cross-check if A is challenged.

CAVEAT — the q4-013 corrupt-dir pattern does NOT transfer directly: ~/src/gufo-f16-bench/qwen4/q4-013/corrupt/ copies are SPARSE header-only files (make_corrupt.py writes the 11,005,152-byte header and truncates to full size; tensor data = holes = zeros). They serve admission/bind negative legs only. An engine A/B run needs the real tensor bytes, so the counterfactual must be a real full copy — here, the header-rebuilt `heretic-nople.gguf` above, never a patch to the original. File-size language, corrected per W10's contradiction note: the source file is 59,402,710,752 bytes on disk (56G as `ls -lh` reports it, W1); the ~37 GB-class figures in prior slices (Q4-015: 37,631,218,176 B resident; Q4-023: 37.28 GB resident) are resident-memory measures, a different measure from on-disk file size — the two were never in contradiction once the measures are named. The rebuilt counterfactual's measured on-disk size is likewise 59,402,710,752 bytes (findings-w11-nople.md). No cheaper in-process counterfactual exists: no Config/weights injection point, and the FP32 reference probe also builds its Config from the GGUF, so it follows the same file — it can grade the PLE-on run, it cannot produce a PLE-off reference from the same file.

Q4-013 corrupt-dir pattern, for the record (W5 §3): dir ~/src/gufo-f16-bench/qwen4/q4-013/corrupt/, env var GUFO_QWEN4_CORRUPT_DIR points here in every neighbour battery; generator q4-013/make_corrupt.py; sparse full-size copies of the real Heretic file, ONLY header bytes (first 11,005,152 B) real/modified, tensor data holes; real file read-only; exactly ONE corruption per copy. PLE-relevant fixtures: n4-ple-layers-2.gguf — qwen4exp.ple.layers array count 1->2, inserts second entry value 2 (multi-entry ple.layers rejection leg already exists); n5-ple-layer-3.gguf — ple.layers[0] value ->3. (Others: n1-width-2560, n2-experts-512, n3-expert-f16, n6-no-expert-count.) Admission tests consume these; LastTest.log (Q4-029+) confirms 176 admission checks incl. real-file A1-A6 + six negatives.

### 4.4 Fixed prompt, harness legs, and the expected counters

Fixed prompt for ALL of Q4-029/031/032, and for this slice: "The capital of France is" -> token IDs **{760, 6511, 314, 9338, 369}**, vocab 248320, ctx 4096, traits qwen4_35b_a3b, OpsForHidden(2048), MTP off, DFlash2 off (W5 §2). Determinism (W4 §3): greedy argmax over Logits() is deterministic; Sync on a fresh session is replay-deterministic (Q4-031: all split schedules bit-identical). Q4-032's PLE-on result on this prompt: argmax = Paris (11751), coherent greedy continuation, 63/64 top-1 vs FP32 reference.

Concrete harness legs (W4 §5; fixed prompt above, fresh autoregressive session, ctx 4096, traits qwen4_35b_a3b, OpsForHidden(2048), MTP/DFlash2 off):

- **Leg 1 (PLE-on, real Heretic):** Model::Load; assert config().ple_layer==1; Sync(prompt); assert NgramRowTotals().rows == 80 (16 heads x 5 tokens; report the dedup/cache/disk split) and the invariant rows == dedup+cache_hits+disk_reads; assert Logits() finite, argmax == 11751 (Paris, the Q4-029/032 PLE-on result); dump logits .bin. Optionally Evaluate a few greedy steps and re-check counters grow by 16/token. Expectation caveat (W4 §3): state the 80 as expectation-to-verify in the log, not as a pre-claim — Sync's `next` hint can pre-gather following tokens if passed; pass no hint.
- **Leg 2 (PLE-off counterfactual, doctored copy A):** same driver, same prompt; assert ple_layer==-1, NgramRowTotals all zero, logits finite; compare vs Leg 1 dump: report max |diff| and differing-argmax positions/count — MUST differ materially (if it does not, that IS the GAP verdict: the blk.1 projection is not entering the computation).
- **Leg 3 (correctness direction, optional in the design — NOT RUN in Q4-034):** FP32 reference_probe on the same tokens (Q4-029 road) would separate "PLE changes the output" (Leg 2) from "PLE changes it the way the format intends". This leg was not run; the proof rests on the A/B + counters (Legs 1–2) plus Q4-033's bit-exact reader and bind_test's blk.1-only binding as prior context. No training-correctness claim is made (see Verdict).

Together (as run): counters prove the gather fires in the forward pass, bind/IsPleLayer gating ties it to blk.1 only, and the A/B proves the projection causally enters the logits. The reference-agreement direction leg was not run (Leg 3 above), so no direction/training-correctness claim is made. Any leg failing names the defect precisely per the slice charter.

What Q4-033 already proved, so this slice does not re-prove it (W5 §1): on 2026-12-15 the reader served 178 rows from 86 distinct IDs in the Heretic GGUF; all 22,784 FP32 values matched an independent Python decoder bit for bit (0 mismatched rows, 0 mismatched floats; 11,008 distinct row/col pairs, 22,784 comparisons incl. repeats; all 178 rows nonzero). That gate covers ONLY row retrieval and Q8_0 decoding of per_layer_token_embd.weight; it does NOT cover PLE use in the forward pass. Its pinned unit test (ngram_test.cpp, registered qwen4exp.ngram) is synthetic-fixture only — CORRECTION (W4 §2): the banked ctest test does NOT load the real GGUF, does NOT read GUFO_QWEN4_GGUF, and has NO skip path; the real GGUF entered Q4-033 through the bench probe rows.cpp, not the test. The env/skip pattern (skip = PASS when GUFO_QWEN4_GGUF is unset) belongs to the sibling real-file tests admission/bind/load/engine_session. Also from Q4-033: Heretic stores contiguous rows in one shard, so it has no physical split-row boundary; the reader's TestReaderRows fixture stores scales and payloads separately and the OpenEncoded callback reassembles each row. Q4-033 counters, for shape: Gather 1 — served 89, file reads 86, cache hits 0, dup copies 3; reversed gather — served 89, file reads 0, cache hits 86, dup 3. Its Qwen4Ple() fixture Config is hand-built (ple_layer=1, ngram 3, heads 16, head_dim 160 in the fixture — fixture geometry; the real file's head_dim is 128 per W1).

Prior forward-pass context the design leans on (W5 §2): Q4-029 — FP32 CPU reference vs engine, 5 positions: top-1 5/5, ends on Paris (11751); 1,241,600 logit pairs finite, only 2 bit-identical, RMSE 0.13777, worst abs 1.03635, full KL max 0.01545; no threshold imposed, no defect found; neighbours 18/18, 119.67 s. Q4-031 — split-prefill bit identity: ALL 15 splits bit-identical to unsplit prefill; 3,724,800 comparisons, 0 differing bits; neighbours 18/18, 124.62 s. Q4-032 — greedy generation: coherent continuation cut by the 64-step budget; teacher-forced FP32 agreement 63/64 (98.4375%), sole disagreement step 6 (engine Germany 9564 vs FP32 Spain 17163); generation was run ONCE only; neighbours 18/18, 119.67 s. Other real-file slices (W5 §2): Q4-015 first load end-to-end, 37,631,218,176 B resident, 100% mincore, no generation claim; Q4-014 Bind 882/882 tensors, 0 unbound, PLE table takes file rows 160003584; Q4-023 engine session constructs on bound Heretic (12 checks, 37.28 GB resident); Q4-030 FP64 per-site oracle tables + separate Heretic FP32 reference run (5x248320 finite, final top Paris), neighbours 18/18, 122.02 s.

Record-format note (W5 §7, the skeleton this record follows): this record is written in the bench dir ~/src/gufo-f16-bench/qwen4/q4-034/Q4-034_RECORD.md; copying it to ~/src/gufo-q4-034/docs/internal/models/qwen4-35b-a3b/Q4-034_RECORD.md is the coordinator's banking step, not part of this record's writing. Opening verdict paragraph first (the one headline claim with exact numbers; what the gate covers and explicitly does NOT cover); then engine path / method (base commit full hash, pin, model path, traits, OpsForHidden(2048), prompt + token IDs, session/API calls, cmp-verification table where files were ported); then results (number tables at full precision in CSV/logs; record rounds to 6 significant digits; hashes where dumps exist); then evidence and limits / verification (bench dir path; which .log/.sh/.py/.bin backs each claim; neighbour battery exact ctest command, env vars, N/N, seconds, no skips; format-check and docs-check outcomes incl. pre-existing failures; honest unproven scope list). Conventions: numbers only from logs ("Numbers come from logs, never from memory" — Q4-034 CODEX_TASK); unproven claims labelled unproven; dates as "December 15, 2026" style; hardware named gfx1151; fork base named by short hash with full hash at first technical mention. Pre-existing known issues to expect (not Q4-034 regressions): docs check 3 errors (Qwen4 page links to missing BENCHMARKS.md and QUALITY.md, lacks an index entry); shared clang-format check fails on 138 files unchanged from 2ada35dc.

*Sources: findings-w4-testpatterns.md (§§1–5) and findings-w5-bench.md (§§1–7) for all of §4. Prior-slice numbers are as reported in those two findings files, which cite the prior records and bench logs; they are context here, not Q4-034 results.*

## 5. Results

### 5.1 PLE-on (real Heretic)

Model::Load succeeded on the real Heretic file; EXIT = 0 (ple_on.log).

| Observable | Value |
|---|---|
| config ple_layer | 1 |
| counters rows | 80 |
| counters dedup | 0 |
| counters cache_hits | 0 |
| counters disk_reads | 80 |
| invariant | 80 = 0 + 0 + 80 — held |
| argmax | 11751 |
| top1_logit | 16.8598 |
| top5 | 11751:16.8598 1259:15.8695 3750:15.8282 31586:15.4691 7201:15.2307 |
| logits dump | logits_on.bin, 993,280 B |
| logits_on.bin sha256 | d17f5e7d08381e8bf814f8c6a3fdd4476a96efbe231159336bcfb0aa3666caf1 |

Fixed prompt {760, 6511, 314, 9338, 369}, fresh session, Sync with no `next` hint (§4.4). Head in the log: 34c8b15316269e2eb88fa78d2863176887f2b9c8.

*Source: ple_on.log; summary in findings-w13-proof.md.*

### 5.2 PLE-off (ple.layers-emptied full copy)

Model::Load succeeded on `heretic-nople.gguf` (header-rebuilt PLE-off file, §4.3); EXIT = 0 (ple_off.log).

| Observable | Value |
|---|---|
| config ple_layer | -1 |
| counters rows | 0 |
| counters dedup | 0 |
| counters cache_hits | 0 |
| counters disk_reads | 0 |
| argmax | 2894 |
| top1_logit | 19.5357 |
| top5 | 2894:19.5357 1575:17.8432 883:17.5422 12572:16.8823 279:16.2923 |
| logits dump | logits_off.bin, 993,280 B |
| logits_off.bin sha256 | 1b1d8de58c0ca64c66fdc29f47e1f5cedb2d89fe935315a1d4b95435e4419ab3 |

Same driver, same fixed prompt {760, 6511, 314, 9338, 369} as §5.1.

*Source: ple_off.log; construction in findings-w11-nople.md; summary in findings-w13-proof.md.*

### 5.3 Logit comparison

Comparison of logits_on.bin vs logits_off.bin by compare_logits.py (compare_logits.log); n = 248,320 values in each dump.

| Metric | Value |
|---|---|
| n_on / n_off | 248,320 / 248,320 |
| max_abs_delta | 15.2935 (log: 15.293471) |
| rmse | 3.09120 (log: 3.091202) |
| mean_abs_delta | 2.45535 (log: 2.455349) |
| exactly_equal_count | 0 |
| top5_overlap | 0 |
| argmax_on / argmax_off | 11751 / 2894 |
| PLE-on top-1 in PLE-off | id 11751 → rank 2719, value 16.8598 → 4.49870 |

Judgement under the decision rule: materially divergent — held. No value is exactly equal, the top-5 sets are disjoint, and the PLE-on winner collapses in rank and value when PLE is removed.

*Source: compare_logits.log; comparison script compare_logits.py.*

## 6. Neighbour battery

Neighbour battery passed **19/19**, EXIT = 0 (neighbours.log; battery.log).

| Measure | Value |
|---|---|
| tests passed | 19/19 (100% tests passed out of 19) |
| EXIT | 0 |
| Total Test time (real) | 133.56 s |
| longest test | qwen4exp.attention_ops, Passed 101.43 s (test #269) |
| battery wall time | 8,228 s (W14_BATTERY_WALL_SEC, battery.log) |
| battery window | 2026-12-18T05:31:00-05:00 → 2026-12-18T07:48:08-05:00 |

Honest time distinction: the 133.56 s is ctest's own test time; the 8,228 s wall time was dominated by the fleet-wide flock queue (plus Nix shell startup) — the two numbers measure different things and are not in tension. Command/env as in neighbours.log: `ctest --test-dir build/gpu-test -R qwen4exp --output-on-failure`, flock-held under ~/src/.gufo-sr-gpu.lock, GUFO_QWEN4_GGUF set to the Heretic file, GUFO_QWEN4_CORRUPT_DIR pointing at the Q4-013 fixtures. No skips reported; no failing tests; no re-runs (findings-w15-battery-harvest.md). Pre-existing noise, not introduced by Q4-034: docs check 3 errors and the shared clang-format check failing on 138 files (see Evidence and limits).

*Source: neighbours.log, battery.log, LastTest.log; harvest in findings-w15-battery-harvest.md.*

## 7. Verdict

**PROVEN — December 18, 2026, gfx1151 (purpleraider).** Config-driven single-layer PLE is demonstrated end-to-end on the real Heretic file: `qwen4exp.ple.layers` = [1] parses to the scalar `ple_layer` = 1, binding is fatal-gated to blk.1 only, and the forward pass gathered 80 PLE rows (rows = 80, dedup = 0, cache_hits = 0, disk_reads = 80; 80 = 0 + 0 + 80) on the fixed prompt {760, 6511, 314, 9338, 369}, producing argmax 11751 with top-1 logit 16.8598. Emptying that one array on the otherwise identical file (header-rebuilt `heretic-nople.gguf`, §4.3/§5.2) yields `ple_layer` = -1, all counters zero, argmax 2894, and a wholly different output distribution (n = 248,320 per dump; max_abs_delta = 15.2935, RMSE = 3.09120, mean_abs_delta = 2.45535, exactly_equal_count = 0, top-5 overlap = 0; PLE-on top-1 id 11751 falls to rank 2719 in PLE-off, value 16.8598 → 4.49870). The gated + conv PLE injection at blk.1 therefore materially changes the output distribution. Neighbour battery: 19/19 passed, EXIT = 0 (§6). What this gate does NOT claim: no claim about training correctness of the PLE semantics; no multi-layer PLE — rejected by construction (config carries exactly one `ple_layer` scalar and fails on >1 entry, §2.1); and the FP32-reference direction leg (Leg 3, §4.4) was not run — the A/B + counters are the proof.

Decision rule: PROVEN iff PLE-on shows ple_layer==1, counter rows==80 with rows==dedup+cache_hits+disk_reads, argmax==11751, AND PLE-off shows ple_layer==-1, all counters zero, and materially divergent logits; anything else is a GAP verdict naming the precise failing leg.

*The verdict paragraph above is identical to the one at the head of this record.*

## Evidence and limits

Evidence for §§1–4 lives in this bench directory: findings-w1-gguf.md, findings-w2-loadpath.md, findings-w3-forwardpath.md, findings-w4-testpatterns.md, findings-w5-bench.md, findings-w6-pin.md; plus (W1) gguf_ple.log, w1_gguf_full.log, inspect_gguf_ple.py; and (W5) the prior-slice bench dirs and records those findings cite.

Evidence map for §§5–7 — each claim to its bench-dir file:

| Claim | Source file(s) |
|---|---|
| PLE-on ple_layer / counters / argmax / top5 / dump hash (§5.1) | ple_on.log; findings-w13-proof.md; logits_on.bin |
| PLE-off ple_layer / counters / argmax / top5 / dump hash (§5.2) | ple_off.log; findings-w13-proof.md; logits_off.bin |
| Logit comparison metrics (§5.3) | compare_logits.log; compare_logits.py |
| Counterfactual construction, header rebuild, spot-verification (§4.3) | findings-w11-nople.md; make_ple_off_v2.py; make-v2.log; verify_spot.py; w11-inspect-nople.log; w11-inspect-orig.log |
| Malformed in-place file, quarantine, reboot inference (§4.3) | findings-w7-pleoff.md; make_ple_off.py; heretic-ple-off.MALFORMED.gguf (quarantined, never run) |
| Battery 19/19, EXIT = 0, 133.56 s test time, 8,228 s wall (§6) | neighbours.log; battery.log; LastTest.log; findings-w15-battery-harvest.md |
| Harness build/run shape | findings-w12-probebuild.md; findings-w14-battery.md; ple_ab.cpp; ple_ab.sh; ple_ab_build.log |

Limits and unproven scope: (1) No blk.1 activation claim — the public surface offers only the black-box observables of §4.2 (counters + logits), per W4. (2) No training-correctness claim for the PLE semantics, and the FP32-reference direction leg (Leg 3) was not run; the A/B + counters are the proof. (3) No multi-layer PLE claim — rejected by construction (§2.1). (4) The reboot link for the malformed-file inspector run is inference, labelled as such in §4.3. (5) Known pre-existing noise, not introduced by Q4-034 (findings-w5-bench.md §7): docs check 3 errors (Qwen4 page links to missing BENCHMARKS.md and QUALITY.md, lacks an index entry); shared clang-format check fails on 138 files unchanged from 2ada35dc.

Contradictions / tensions found between the findings files — disposition in this final record: (i) doctored-copy size — RESOLVED in §4.3: W4 §4's ~37 GB and W1's 56G on disk are different measures (resident bytes vs on-disk file size, 59,402,710,752 B); the rebuilt counterfactual's measured on-disk size is 59,402,710,752 B, equal to the original, per findings-w11-nople.md. (ii) PLE table row count phrasing — W2 (weights.cpp:328-342) takes the bound table's rows from file dims[1] (= 160003584 per W1) with ple_rows = max(offset+vocab) (= 160003086) as the minimum the file must satisfy, while W3 §a.3 phrases the bound table as `ple_head_dim x ple_rows`; the 498-row difference is the same difference W1 flags as not established by its log and Q4-033/W5 describe as additional file rows. Disposition: this record states the harness counter rows exactly as ple_on.log/ple_off.log print them (80 / 0, §5) and does not collapse the two table-row counts into one.

*Format skeleton source: findings-w5-bench.md §7, checked against docs/internal/models/qwen4-35b-a3b/Q4-033_RECORD.md in ~/src/gufo-q4-034 for voice/structure (short opening verdict paragraph, method/results tables, verification close).*
