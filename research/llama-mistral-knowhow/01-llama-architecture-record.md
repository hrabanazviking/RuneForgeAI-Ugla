# 01 — The Llama Architecture Record (PROVEN rows only)

Evidence key: `01 §x` = cross-audit Piece 01; `Wave` = Aesir
`docs/MODEL_WAVE_CLOUD_HYPERVISOR_EPYC.md`. Backends are stated per row;
Aesir's wave numbers are CPU numbers (VM CPU / laptop CPU) and, per the
record itself, wave walls were measured under heavy contention and are
comparative only — verdicts and ratios transfer, absolute seconds do
not (04, DO NOT TRANSPLANT #8).

## 1.1 The Stheno crown — the llama reference result

**PROVEN-IN-RUNS (VM CPU + laptop CPU).** L3-8B-Stheno-v3.2 (arch
`llama`) is one of the wave's three crowns, at **Q3_K_M**
(GGUF 4,018,917,920 B; laptop RSS 4,765–4,776 MB) (01 §4.1, §5.2).

- Wave verdict: Q3_K_M CORRECT — battery 220.38/232.19/193.47/319.05 s,
  RSS 4.76 GB, clean structured JSON; oracle prefixes t1 88 chars /
  t2 42 chars before a near-tie word flip — long agreement for an 8B at
  3 bits (Wave, crown section).
- Full ladder re-measured in Part II (S-037, laptop CPU): **every rung
  PROVEN / engine-faithful** — Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q2_K,
  IQ2_M. Teacher-forcing vs the CPU oracle, rank-0 of 200: Q3 191,
  Q4 189, Q6 189, Q5 188, Q2 190, IQ2_M 189; **rank ≤2 = 195/200 on
  every rung** (01 §4.1). The single beyond-band step per leg is the
  step-0 prompt-boundary comparator effect (court D-05), not an engine
  divergence (01 §3 rule 4).
- Crown tuning sweeps found **no gain** on threads / `PAR_MIN_WORK` /
  prefill cap / VNNI (S-038; 01 §2.6): once output columns are threaded
  bit-identically, the remaining decode wall is weight-streaming.
- The kind-11 (Q3_K) coefficient/vector hoist (S-042) was proven *on
  this crown*: decoded scratch row bit-identical by construction, ids
  bit-identical to the S-037 crown, tf-CPU 191/200 rank-0 reproduced
  exactly, for a modest ~1–5% (01 §2.4).
- Cross-site agreement: Stheno rows are part of the S-047 consistency
  proof — ids agree across VM and laptop sites; wall gaps adjudicated
  as contention (D-14) (01 §6).
- **Not run:** Stheno Q8_0 and IQ3_M were never in the laptop store and
  were not run (01 §7). Do not cite them as covered.

**Design rule L-1.** *A llama family's reference artifact should be a
mid-quant crown (Q3_K_M/Q4_K_M class) graded by teacher-forcing rank +
logit gap against a raw CPU oracle, with rank ≤2 / sub-logit gap as the
faithful band — not by free-running text similarity.* (01 §3, §4.1)

## 1.2 The other llama families in the wave

All **PROVEN-IN-RUNS** (01 §4.1):

| Family | Rungs | Headline verdicts |
|---|---|---|
| SmolLM2-1.7B-Instruct-heretic-i1 | Q4_K_M, Q6_K, Q5_K_M, Q3_K_M, IQ2_M, IQ1_S | All CORRECT; IQ1_S CORRECT-as-faithful (coherence class, §1.5) |
| Oprius-3.1-1.1B (static) | Q4_K_M, Q6_K, Q5_K_M, Q3_K_M, Q2_K | All CORRECT-with-caveat: the model ignores a JSON-only instruction on **both** engines; divergence proven to be cross-engine f16 epsilon flips on a flat distribution (token counts 213=213, peaked probes exact). VM-only; no laptop re-test |
| Oprius-3.1-1.1B-i1 | Q4_K_M, Q6_K, Q5_K_M, Q3_K_M, Q2_K, IQ2_M, IQ1_S (270 MB → 903 MB) | Full ladder re-measured S-032; all PROVEN/engine-faithful except IQ1_S (NOT PROVEN by construction) and the D-03 anomaly (OPEN, §1.6) |

Oprius-static is the standing warning that **a model can misbehave
identically on both engines**: the caveat is a property of the file,
not a defect in either engine, and only oracle comparison separates the
two (01 §4.1).

## 1.3 Spill token-identity — the residency lesson

**PROVEN-IN-RUNS (GPU line).** S-011, the campaign record's only
GPU/spill proof: Llama-3 with `gpu_layers=31/32` produced output
**token-identical to whole-GPU runs** at VRAM 4,746 MiB (01 §5.2).
Post-wave J-021 generalised dense spill with a spill token-identity
re-proof (commit `9690ecfe`). Aesir source homes:
`aesir_engine/core/llama3_spill.mojo`, `weight_residency.mojo`,
`gpu_weight_residency.mojo`, `dense_residency.mojo`, with tests incl.
`test_llama3_spill.mojo`.

Scope honesty: S-011 is a spill *foundation* proof, not a wave-family
placement proof; the three crowns all fit whole in the VM envelope and
were proven without spill (01 §5.2, S-045). Per-crown spill roads
(S-155 etc.) remain roads, not results.

**Design rule L-2.** *Any partial-residency / offload path in a Gufo
llama family must ship with a token-identity proof against the
whole-resident run on the same artifact and prompt set. Residency is a
numerics claim, not a memory claim.* (01 §5.2)

**Design rule L-3.** *Size the runtime context from the file, and
budget RSS above file size accordingly* — the Ministral record (§02)
shows RSS running ~1.2–1.6 GB above file size when the runtime context
is taken from GGUF metadata (262144 there); Stheno Q6_K was MARGINAL in
the VM envelope at RSS 7,040 MB against 7,935 MB total (01 §5.2, Wave
S-045 notes). Gufo's venue differs (128 GB Strix Halo), but the sizing
rule — measure RSS, never assume file size — transfers.

## 1.4 Llama GGUF anatomy for the family builder

Tensor naming (ggml convention, as Aesir's loader/profiles consume it;
verified in Aesir source `aesir_engine/core/dense_gqa_profile.mojo`,
`dense_residency.mojo`):

- Globals: `token_embd.weight`, `output_norm.weight`, `output.weight`
  (output may be tied to `token_embd.weight` — handle absence).
- Per layer `blk.{i}.`: `attn_norm.weight`, `attn_q.weight`,
  `attn_k.weight`, `attn_v.weight`, `attn_output.weight`,
  `ffn_norm.weight`, `ffn_gate.weight`, `ffn_down.weight`,
  `ffn_up.weight`. Optional per architecture: `attn_q.bias` /
  `attn_k.bias` / `attn_v.bias`, `attn_q_norm.weight` /
  `attn_k_norm.weight` (QK-norm — present in qwen lines, gated
  per-arch; see §03).
- Metadata keys are arch-prefixed (`llama.context_length`,
  `llama.embedding_length`, `llama.feed_forward_length`,
  `llama.attention.head_count`, `llama.attention.head_count_kv`,
  `llama.rope.freq_base`, …); Aesir's loader matches by suffix
  (`.context_length`, `.rope.freq_base`, …) in
  `aesir_engine/loader/gguf.mojo` — a useful robustness pattern when
  arch prefixes vary.
- Worked example on disk (Z13): SmolLM2-1.7B i1 GGUFs carry 218
  tensors / 52 metadata KV pairs (read from the IQ2_M file header in
  this campaign's fixture store, `~/src/gufo-fixtures-models/`).

RoPE / BOS / EOS handling as Aesir proved it for llama:

- Llama RoPE is the NeoX (split-half) pairing in Aesir's record — the
  interleaved (GPT-J) pairing is the failure mode that qwen3 fell
  through to (§03); the llama path was never the broken one, which is
  exactly why the gate must be explicit per architecture rather than
  defaulted (01 §5.1).
- Prompts are rendered **from each file's own GGUF chat template**,
  byte-exact: Stheno's template puts two spaces after
  `<|end_header_id|>` and the battery prompts were rendered exactly
  per it (Wave, Stheno section). A template rendered "approximately"
  is a different input and invalidates the grade (raw-oracle rule,
  01 §3 rule 1).
- Tokenizer parity is checked, not assumed: SmolLM2 184 vs 185 tokens
  was a trailing-newline convention, identified and closed as a
  convention, not a bug (01 §3, corpus fixtures).

**Design rule L-4.** *The probe/config layer must read every
architecture parameter from the file's own metadata and template;
no llama constant (rope base, BOS behaviour, EOS id, template) may be
hard-coded from "how llama usually is".* (01 §3, §4.2, §5.1)

## 1.5 Quant mixes seen in the wild (llama-arch files)

**PROVEN-IN-RUNS / census (01 §1.3, §4):**

- Dispatch is per-tensor everywhere: the S-079 census found **270/271
  LM files mixed-type** (244/271 mixed even excluding F32 norms).
  File-level labels (Q4_K_M, IQ2_M, …) are recipes over tensor types,
  not types. IQ2_M = IQ2_S blocks with IQ3_S/IQ2_XS and K-type
  minorities; IQ3_M mixes IQ3_S + IQ3_XXS + K types. Unsloth-dynamic
  (UD) files are the extreme case of the same per-tensor dispatch and
  need no UD-specific path.
- The i1 files this campaign already holds (llama-arch, pinned on the
  Z13, `~/src/gufo-fixtures-models/SHA256SUMS.txt`):
  - `SmolLM2-1.7B-Instruct-heretic.i1-IQ1_S.gguf` — sha256
    `ba83f02cffb22ff1d7f93d57b4276d187e8159f3e54e2154fc03ca2864e16559`
  - `SmolLM2-1.7B-Instruct-heretic.i1-IQ2_M.gguf` — sha256
    `71b43b8bdfa92496df78834484393ade3199d8ec0c74a38849a593a27cddad9d`
  - `Oprius-3.1-1.1B.i1-IQ1_S.gguf` (t3-fixtures store) — sha256
    `704fee0dbbf1d11a1e4c506c30a358be8154ee0be477d1a06e693adaa82432d2`
- Ministral's IQ files carry a **Q5_K embedding** (Wave, Ministral
  section) — mixed files put *different* quant types in the embedding
  than in the blocks; see the phase-4 trap below.
- IQ1_S fidelity boundary (applies to every llama i1 file):
  **token-exact parity is NOT PROVEN BY CONSTRUCTION** (S-029, court
  D-01) — ggml's own CPU and CUDA IQ1_S kernels disagree with each
  other (forced ids 25 vs 4142 at sys3 step 1; Aesir 510), while
  Q4_K_M and IQ2_M controls are 16/16 exact in both backends. IQ1_S is
  graded **faithful-by-coherence**; the successor grading program is
  S-095 / roadmap T3 (01 §1.3, §7). IQ2_M, by contrast, is PROVEN
  faithful on SmolLM2, Oprius-i1, Stheno, Zen, Gemma-4 (01 §1.3).

## 1.6 Every llama pitfall Aesir hit, as design rules

1. **IQ embedding trap (phase-4 defect).** `_embed_token_into`
   dispatched only Q8_0 and K kinds 10–14 and sent every other
   quantized format through the Q4_0 block decoder — IQ-quantized
   embeddings collapsed every prompt to `<unk>` while block GEMMs were
   correct. Fix: per-format embedding decode; any unhandled quantized
   format **raises** instead of falling through. End-to-end proof:
   Oprius-i1 IQ2_M, whose `token_embd.weight` is IQ3_S (01 §1.3).
   **Rule L-5: the embedding lookup must dispatch on the embedding
   tensor's own type, cover every type the GEMM route admits, and
   fail closed on the rest. Embedding branches beyond IQ3_S/IQ2_S are
   NOT proven end-to-end in Aesir's record — a Gufo family must prove
   each one it admits.**
2. **Stack-escaped codebook (phase-3 defect).** The IQ codebook grid
   in a stack `InlineArray` whose pointer escaped had its storage
   reused mid-call depending on codegen layout — the merged build
   mis-generated (EOS loops) while the identical source in another
   build behaved. Fix: heap-allocate the grid, free after the row
   loop (01 §1.3). **Rule L-6: quant codebook/grid tables in kernel
   code have explicit, owned lifetimes; "works in one build" is not
   evidence a table lifetime is sound.** (Mojo-toolchain-shaped in
   Aesir; the lifetime discipline transfers to C++/HIP constant and
   LUT handling.)
3. **Template-rendered oracle (Zen "root cause #2").** Grading
   against `llama-cli --single-turn` manufactured a divergence that
   vanished when the oracle ran raw — llama.cpp itself then produced
   Aesir's exact trajectory token-for-token (01 §3 rule 1).
   **Rule L-7: the oracle runs raw on the identical input; template
   rendering, BOS rendering, backend mismatch, and step-0 boundary
   effects are named comparator-artifact classes to exclude before
   suspecting the engine (court D-02/D-05/D-10/D-12).**
4. **Scalar decode pocket.** Scalar per-lane IQ decode was ~90% of
   single-row GEMM cost (IQ2_M ≈2.02 s/tok vs ≈0.24 s/tok for K
   kinds); width-16 SIMD lane decode gave ≈3× (S-030), while batched
   prefill bought only ~1.4× (01 §2.2, §2.5). **Rule L-8: in decode
   GEMV, the dequant decoder's vector width is the lever; do not
   spend the budget on prefill batching first.** This campaign's Gufo
   side already embodies the same finding in the Sub16 scheme
   (02 §4).
5. **Q8_0 scalar pocket at scale (S-150 / D-11).** Q8_0 correctness
   PROVEN at 7B (tf-CPU 199/199, fr-CPU bit-identical) but speed
   REFUTED (~25× the K rungs) because its fast range decoded blocks
   with a scalar per-lane loop into a full-width f32 scratch; the
   2.88× decode-once result is a 3B/VM result only (01 §2.3, §7).
   **Rule L-9: never cite a quant rung's small-model wall as its
   baseline; grade speed per rung at the family's real scale.**
6. **File degeneracy is real (Coder-3B Q3_K_M; Coder-7B Q2_K).** Some
   files are degenerate on *both* engines — both fall into the same
   garbage attractor (01 §4.1). **Rule L-10: before filing an engine
   defect on one file, run the reference on the same file; identical
   misbehaviour closes the row as file degeneracy (court class).**
7. **D-03 — OPEN.** Oprius-i1 IQ1_S t1 step-1 anomaly (rank 38 /
   gap 2.432 at a still-shared context step) is carried open with a
   comparator-stability re-check as its re-open path (01 §7). It is
   recorded here so a llama crew re-checks it rather than
   rediscovering it; it is not a proven defect.
