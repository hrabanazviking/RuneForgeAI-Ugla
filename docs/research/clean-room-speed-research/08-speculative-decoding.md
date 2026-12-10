# 08 — Speculative Decoding Across the Three Engines

Speculative decoding is the one technique all three engines implement in
depth, independently, with different draft sources and different governance —
which makes it the best natural experiment in this study. The shared core is
a theorem: if a cheap drafter proposes tokens and the target model verifies
them with correct rejection sampling, the output distribution is *identical*
to non-speculative sampling, so speculation is a pure speed technique with
no quality trade. Everything else — what drafts, how many, when to stop,
what verification costs — is engineering, and the three engines' engineering
diverges exactly where their products do.

## 1. The verification step and its economics

A speculative round proposes up to K draft tokens, runs the target once over
the K+1-wide window (the extra column is the bonus position), accepts the
longest prefix of drafts consistent with the target's own decisions, and
emits one correction/bonus token at the first divergence. Yield per round is
between 1 and K+1 tokens for roughly one token's worth of weight reads plus
a wider activation pass — because at decode the forward pass is
bandwidth-bound, widening it from 1 to K+1 rows costs far less than K+1
separate passes. Expected tokens per round grow geometrically with per-token
acceptance probability, which is why every governance mechanism in this
volume ultimately optimises acceptance × width against verification cost,
and why the win inverts at large batch sizes (where the forward pass becomes
compute-bound and draft rows crowd out real requests' rows) or at low
acceptance (where the draft cost is paid for one token anyway).

State discipline is the hidden cost. Draft positions write KV (and, for
hybrid models, recurrent transitions) that must be *discardable*: NInfer's
paged layout uses per-row valid-column discipline and GDN replay records
bound to the pre-round state, so rejection discards records rather than
unscrambling state; vLLM writes draft KV into the request's blocks and rolls
back by token count; Strata verifies windows whose rows are transient by
construction and commits only the accepted prefix. An engine whose state
cannot roll back cannot speculate — this is a *prerequisite* to check before
adopting anything else in this volume.

## 2. Draft sources, inventoried

**MTP (multi-token prediction heads).** The target model's own auxiliary
heads draft. NInfer: K = 1..5, with a `ProposalHead {Full, Optimized}` choice
(the optimised head is a cheaper proposal path), speculative weights
versioned and hashed inside the artifact like any other weight (the HEAD
commit of the studied tree is an MTP weights update). Strata: the model's
MTP layer drafts up to 3 tokens (`--spec 4 --spec-min-p 0.5` defaults: depth
and the confidence threshold for extending a draft), its forward graph-captured
per step count, its hidden norm optionally per-stream, and its draft
vocabulary restrictable to a script subset (`--draft-vocab`
en/cyrillic/fr/latin — worth +10–26% on matching languages and ~110 MiB of
VRAM in the project's own table, because the draft head's output projection
shrinks). vLLM: native MTP heads reused where the model has them (e.g.
DeepSeek-style, `vllm/models/deepseek_v4/common/spec_decode.py`). MTP's
virtue is zero extra model to load and drafts conditioned on the target's own
hidden states; its limit is the head's fixed horizon and fidelity.

**DFlash / DFlash2 (block-diffusion drafters).** A separate small
block-diffusion model denoises a whole block of future tokens in parallel,
conditioned on **taps** — hidden states harvested from selected layers of the
main model during its forward. NInfer: K = 1..15 for DFlash/DFlash2 as
companion weights in the artifact; the controller "finalizes each row in
prefix order before choosing the physical route" for DFlash2. Strata:
`dflash2.cpp` + `dflash2.cu`, drafts graph-captured per block size with a
tree mode (`exec_tree_`), taps exposed in the Metal window too
(`taps_enable`, `tap_deliver`); weights by Inco AI/z-lab (Apache-2.0),
kernels partly adapted from tjm8874 (MIT, per `notices/`). vLLM: `dflash/`
and `dflash2/` speculators among its research-frontier set. Block drafting
parallelises the draft itself — the draft cost stops scaling with K — at the
price of a second model to load, tap plumbing through the target's forward,
and block-level (rather than token-level) confidence structure.

**DSpark.** Inkling-2-Mini's backend in NInfer (K = 1..7, query width K+1)
and a named speculator family in vLLM's tree (`dspark/`, alongside `dfly/`
and `dspine/`). Its presence in two trees as a distinct slot — not a variant
flag — reinforces the architectural point: draft source is a *pluggable
policy*, and engines that hard-wire one source age badly.

**EAGLE / EAGLE-3.** vLLM's flagship model-based drafter
(`spec_decode/eagle/speculator.py`, `eagle3_utils.py`): a small head consumes
the target's hidden states (EAGLE-3: multi-layer features) and drafts
autoregressively at a fraction of target cost. NInfer and Strata have no
EAGLE implementation (checked in their speculative trees) — their
hidden-state drafting is done by MTP and DFlash taps instead. The mechanism
family is the same (draft from target features); the packaging differs.

**Draft-model speculation.** vLLM's `autoregressive/speculator.py`: a
separate small model (same tokenizer family) drafts; the target verifies.
Simplest to add, most general, costs draft weights and a second model's KV.

**N-gram, suffix, and prompt lookup.** Zero-model-cost drafting: match the
recent suffix against the prompt/history and propose the continuation that
followed last time. Strata's suffix drafter (`suffix_drafter.cpp`) proposes
up to 5 tokens, gated by measured acceptance (`--lookup-chain-min` default
3; project-measured: code edits 6–11% faster, other text unchanged), and its
n-gram/PLE machinery doubles as a statistical drafter (`coupled_draft.hpp`).
vLLM carries n-gram and suffix methods in its speculator dispatch. NInfer
has **none** of this (checked and absent) — its bet is depth of governance
over breadth of sources. Lookup drafting is the cheapest speculation there
is and the most workload-dependent: near-useless on novel prose, excellent
on code edits, retrieval-heavy, and templated text — which is why both
engines that have it gate it by measurement rather than enabling it blindly.

## 3. Verification mechanics

Greedy verification accepts the longest prefix matching the target's argmax.
Sampling verification uses the rejection rule: accept draft token x with
probability min(1, p_target(x)/p_draft(x)); on rejection, sample from the
normalised positive difference (p_target − p_draft)₊. Both preserve the
target distribution exactly. The implementation details that matter:

- **Where the probabilities come from.** Strata's `row_top_prob` (and its
  split variant, bitwise-identical reduction order) extracts the needed
  probabilities from the verify pass without a second pass over logits.
  NInfer's sampling op carries distinct RNG purposes for acceptance,
  correction, and bonus (`SpeculativeAccept`, `SpeculativeCorrection`,
  `SpeculativeBonus` as counter-based subkeys), and its candidate machinery
  (Top-20 sortable keys + LSE, Volume 01 §9) supplies exact target
  probabilities from the same scan that samples. vLLM runs verification
  sampling on-GPU in the worker, sharing the sampler machinery with ordinary
  sampling.
- **Penalty correctness across the window.** NInfer applies penalties using
  committed counts *plus* occurrences inside the current draft columns, so a
  token drafted twice is penalised as if already generated twice — exactly
  matching sequential semantics. Any adopter must check this: naive window
  sampling silently changes penalty semantics, and with them the output
  distribution the theorem promises.
- **Tree verification.** Where drafts branch (DFlash2 tree mode in Strata,
  `tree_verify_kernels.cu`; EAGLE trees in the wider literature vLLM's tree
  support reflects), verification walks a tree of candidate continuations in
  one pass and accepts the best path. NInfer explicitly does **not** do tree
  attention — acceptance is a linear prefix per row. Trees buy acceptance at
  the price of wider, more complex verify passes; the linear design keeps
  the verify pass a small prefill-shaped kernel with bucketed shapes.

## 4. Governance: how much to draft

This is where the engines differ most, and where the study's most
transferable idea lives.

**NInfer: a fitted, online-updated cost model.** Draft length K is
startup-fixed as a maximum (graphs and buffers are built for it); the
*attempted* extent per row/round is governed by `SpeculativeCostModel`, which
predicts a round's milliseconds from a 16-feature description (physical
batch shape, logical rows, width, MTP steps, head columns, active target
tokens, proposal rows, target/proposal context buckets, expert counts,
hybrid token counts). The model is fitted at startup to timed anchors
measured on the real hardware (`speculative_calibration.h`), then updated
online once per retired step with per-cell corrections (`OnlineCell` keyed by
rows/width/steps/head-columns/buckets/residency). The growth policy grows the
attempted extent when recent acceptance is high *and* the cost model says the
marginal draft is profitable; `SpeculativeLengthPolicy {Adaptive, Fixed}`
exposes the choice, Adaptive by default. Published results (project's own):
80.1%–86.9% acceptance under DFlash2 K=7 on Qwen4/Spark, decode 1.34×–2.93×
over MTP0 across context lengths, sustained at C=1..32.

**vLLM: dynamic schedule lookup + acceptance estimation.** The draft length
adapts via `build_dynamic_sd_schedule_lookup` (imported by the scheduler)
indexed by observed conditions, with `acceptance_estimator.py` and
`adaptive_verification.py` estimating acceptance online. The motivation is
stated plainly in its design: speculation that wins at batch 1 can lose at
batch 256, so the schedule must be a function of batch state, not a constant.
The lookup is a coarser instrument than NInfer's regression — a table rather
than a fitted model — but it is indexed by the fleet variable that matters
most in serving (batch size), and it lives where the budget is decided (the
scheduler).

**Strata: per-source competition under a policy.** Four draft sources propose
into one window; `draft_policy.cpp` sizes each source's contribution from
per-source acceptance/cost statistics, `draft_cap.hpp` caps, and
`gated_proposal.hpp` admits only proposals worth a window slot. MTP drafts
extend only above a confidence threshold (`--spec-min-p`). Governance here is
*portfolio* governance: not "how long should the one drafter draft" but
"which drafter's tokens deserve window rows this step".

Three governance philosophies — fitted regression (NInfer), condition lookup
(vLLM), source competition (Strata) — and one shared refusal: none of them
ships a bare fixed K with no feedback. A fixed draft length is the only
design in this space that is reliably wrong, because acceptance varies with
content, context, and batch by factors, not percents.

## 5. Interaction with graphs, KV, and grammars

Speculative rounds are why NInfer's decode widths run W=1..16 and why its
QSA/MLA chains keep constant node counts across buckets: the verify pass must
be graph-patchable like any decode step. Strata graph-captures the MTP head
per step count and DFlash2 per block size. vLLM gives draft and verify passes
their own CUDA-graph utilities so speculation does not forfeit graph-mode
decode. KV interaction is §1's rollback discipline. Structured output adds a
fourth interaction in vLLM: grammar state must advance/rewind consistently
with acceptance, so the grammar bitmask applies at verification positions
too — an adopter combining speculation with constrained decoding must treat
the grammar state machine as rollback-capable state, like KV.

## 6. Determinism caveats

Speculation changes which kernel shapes run, and kernel shapes can change
rounding: Strata documents that temperature-0 output can legitimately differ
between draft configurations (i-quant CPU experts round differently in
one-token vs multi-token groups) and offers `STRATA_IQ_MT_MIN=1` to force
shape-independence at 1–3% cost. NInfer's counter-based RNG makes *draws*
independent of batch composition and scheduling order, which removes one
source of divergence but not kernel-shape rounding. The honest summary:
speculative decoding preserves the *sampling distribution* exactly, and
preserves *bitwise* output only when the underlying kernels are
shape-invariant — a property that must be engineered separately, and priced.

## 7. Decision rules for an adopter

1. Start with the draft source your models already carry (MTP heads if
   present; lookup drafting costs nothing to add and pays on repetitive
   workloads immediately).
2. Make rollback free before making drafting clever: valid-column discipline
   or token-count rollback for KV, transition records or state snapshots for
   recurrent layers.
3. Govern adaptively from the first version — even a two-entry lookup
   (batch size × recent acceptance) beats a fixed K; fit a cost model when
   you have the telemetry to feed it (NInfer's design is the reference).
4. Keep the verify pass inside your graph/bucket discipline; a speculative
   path that falls out of graph capture often loses more to launches than it
   gains in tokens.
5. Measure acceptance per source and per workload class, and let sources
   compete for window rows when you have more than one (Strata's policy) —
   and publish the determinism caveat with the feature, as Strata does.

## 8. Worked acceptance arithmetic

The governance question — how long to draft — has a closed-form intuition
worth writing down. If per-token acceptance probability is α and drafts are
independent-ish, a round drafting K tokens yields an expected
(1 − α^(K+1)) / (1 − α) tokens (the accepted prefix plus the bonus token),
while costing roughly one target pass over K+1 rows plus the draft cost.
At α = 0.85 (NInfer's published DFlash2 range on Qwen4 is 80.1%–86.9%), K = 7
yields ≈ 5.2 tokens per round; at α = 0.5 the same K yields ≈ 2.0; at
α = 0.3, ≈ 1.4 — barely above the 1.0 of no speculation, while still paying
for an 8-row verify pass and the drafter. The marginal draft is profitable
exactly while α^K × (value of a token) exceeds the marginal verify-row cost,
which is why the optimal K collapses as acceptance falls and as batch size
rises (verify rows become expensive when they displace other requests'
rows). NInfer's cost model is, in effect, a machine for estimating both
sides of that inequality from live features; vLLM's lookup tabulates it by
batch regime; Strata's per-source statistics estimate α per source. An
adopter without any of the three is not running a simpler system — it is
running the same inequality with the values guessed once, at build time, by
someone who had not seen the workload.

Two corollaries deserve emphasis. First, *draft cost is not draft length*:
a block drafter (DFlash2) pays a near-constant cost for the whole block,
which flattens the cost side and pushes optimal K upward — one reason block
drafters pair naturally with larger K (1..15) than MTP heads (1..5).
Second, acceptance is *content-structured*, not a workload constant: code,
templated prose, and quoted context accept at rates far above novel prose,
which is why lookup drafting (α near 1 on repeated text, near 0 elsewhere)
must be gated per-offer by measurement, as Strata gates it, rather than
enabled per-deployment.
