# Aesir IQ prior evidence (adopted under transplant T2)

## Provenance

Source: RuneForgeAI Project Aesir wave campaign, as inventoried in the
Aesir x Gufo cross-audit, Piece 01 (`01-aesir-asset-inventory.md`,
2026-11-29), section 4.1 (nine-family per-rung teacher-forcing verdict
tables, with the crowns), section 1.3 (IQ fidelity knowledge), and
sections 1.1/1.4 (dequant design and grid arithmetic). Adopted
under transplant T2 of the cross-audit transfer roadmap (Piece 04),
2026-11-30. Aesir itself stays paused and read-only; this note is a
transcription of its published verdicts, not a re-measurement. No
Aesir code was run and no Aesir repository was written.

What this evidence is for: these are prior verdicts. The fork's IQ
fidelity corpus and its Qwen-route admission work (T1) must reproduce
or answer to them. A Gufo result that contradicts a verdict below is
a divergence to be classified, not silently overwritten. Absolute
wave wall-clock times are not transcribed as targets: they were
measured under heavy contention on a CPU venue and the source record
forbids citing them as baselines. Verdicts, ratios, and designs
transfer; absolute seconds do not.

## Grading discipline (the method the verdicts were produced under)

- Raw-oracle rule: never judge an engine against a template-rendered
  comparator (`llama-cli --single-turn` re-renders the input through
  the GGUF chat template, injecting a default system prompt - a
  different input). Grade against the reference on the same GGUF,
  greedy, run raw on the identical input.
- Teacher-forcing rank + logit gap on the RAW prompt: grade by the
  teacher-forcing (tf) rank of the engine's argmax against the
  oracle's distribution plus the logit gap, not by free-running text
  similarity. Oracle backend recorded per row (tf_oracle / fr_oracle).
- Near-tie band: rank <=2 with a sub-logit gap = faithful.
- CPU engine vs CPU comparator only; backend recorded per row.
- Comparator-artifact verdict classes: template rendering, BOS
  rendering, backend mismatch, and prompt-boundary step-0 effects
  each fake divergences that are in neither engine's maths. Check
  the comparator before suspecting the engine.
- Every model sha256-pinned before it runs; every number from files,
  git objects, or catalog listings. Walls under contention are not
  baselines: where ids agree and walls differ, it is contention (D-14).
- Numerics gates for engine changes: generated ids bit-identical to
  crown trajectories + tf-CPU grades reproduced exactly.

## Crowns

| Family | Crown rung |
| --- | --- |
| Qwen2.5-Coder-3B-Instruct-heretic (qwen2) | Q8_0 |
| Qwen2.5-Coder-7B-Instruct-heretic (qwen2) | Q4_K_M |
| L3-8B-Stheno-v3.2 (llama) | Q3_K_M |

Crown baselines (S-034, laptop CPU, uncontended): Coder-7B Q4_K_M
probe + battery t1-t4 all bit-identical to wave-era VM crown ids;
tf-CPU 199/199 rank-0; RSS peak 5,168 MB. All three crowns' sha256
verified against HF LFS pins on the laptop store (S-034: all 5
declared Coder-7B rungs verified).

## IQ fidelity knowledge

- IQ2_M: PROVEN faithful. Zen (S-026/S-031); SmolLM2 (S-031: tf-CPU
  16/16 + 47/48, miss rank 1 / gap 0.230; fr-CPU identical 16/16; ids
  bit-identical to the wave fixed build); Oprius-i1 (S-032: 43/48
  rank-0, 48/48 <=2); Stheno (S-037); Gemma-4 (S-040).
- IQ1_S: token-exact parity NOT PROVEN BY CONSTRUCTION (S-029, court
  D-01). ggml's own CPU and CUDA IQ1_S kernels disagree with each
  other (sys3 step 1: forced ids 25 vs 4142; Aesir 510), while
  Q4_K_M and IQ2_M controls are 16/16 exact in both backends; no
  faithful implementation can be token-exact against both. Confirmed
  on Zen, SmolLM2, Oprius-i1, Gemma-4. What is proven: IQ1_S runs and
  generates 1-bit-class output graded faithful-by-coherence (e.g.
  SmolLM2 IQ1_S in-wave CORRECT-as-faithful, structured output
  generating freely; note llama.cpp RAW is itself incoherent on that
  file untemplated). Successor measure = coherence grading, road
  S-095 (transplant T3).
- IQ2_M is a FILE mix, not a tensor type: IQ2_S blocks with
  IQ3_S/IQ2_XS and K-type minorities. IQ3_M mixes IQ3_S + IQ3_XXS +
  K types. Dispatch is per-tensor everywhere (S-090 census: 270/271
  LM files mixed-type; 244/271 mixed even excluding F32 norms).
  Fixtures must be mixed-type too.
- Dequant design carried with the verdicts: decode-once width-16
  SIMD GEMM per IQ kind; SIMD lane decoders proven bit-identical to
  the scalar decoders per kind (S-030/S-084/S-087). Exact f32
  polynomial grid evaluations preserved by the SIMD decoders -
  IQ2: -9d^3+27.5d^2-1.5d+8; IQ1_S: -0.5d^3+1.5d^2-1; IQ3_XXS:
  4+8d+2*(d//7) - signs by 1-2*bit arithmetic, (coef*gv)*sign order.
- Scalar-decode cost finding (S-030): in single-row GEMMs the scalar
  per-lane IQ decode was ~90% of IQ cost (IQ2_M decode ~2.02 s/tok
  vs ~0.24 s/tok for K kinds, laptop CPU); the width-16 SIMD decode
  fix gave ~3x (Zen-4B IQ2_M sys3 36.51->12.08 s, 3.02x; t1
  125.40->46.52 s, 2.70x), numerics proven unchanged three ways.
  Batched prefill bought only ~1.4x: decode is the lever.
- IQ block geometry (256 values per super-block): IQ1_S 50 B,
  IQ2_XXS 66 B, IQ2_XS 74 B, IQ2_S 82 B, IQ3_XXS 98 B, IQ3_S 110 B;
  post-wave IQ1_M 56 B, IQ4_XS 136 B, IQ4_NL 144 B per 256.
- IQ embedding defect class (wave phase 4): an embedding dispatch
  that routes unknown quantized formats through the Q4_0 decoder
  collapses every prompt to <unk>. Proven end-to-end for IQ3_S
  embeddings (Oprius-i1 IQ2_M file) and IQ2_S unit fixture; other IQ
  embedding kinds not proven end-to-end in the wave.

## Nine-family per-rung verdict tables (Piece 01 section 4.1)

Each family ran a declared matrix of ~5-7 quant rungs x the 4-leg
Aurelia battery (t1-t4) plus peaked probes, on the VM (wave) and
re-measured on the laptop line (Part II, S-026-S-044). Verdicts are
transcribed per family; slice ids are the Aesir campaign slices the
verdict rests on.

### 1. SmolLM2-1.7B-Instruct-heretic-i1 (llama)

Rungs: Q4_K_M, Q6_K, Q5_K_M, Q3_K_M, IQ2_M, IQ1_S.

| Rung | Verdict |
| --- | --- |
| Q4_K_M | CORRECT |
| Q6_K | CORRECT |
| Q5_K_M | CORRECT |
| Q3_K_M | CORRECT |
| IQ2_M | CORRECT (S-031: tf-CPU 16/16 + 47/48, miss rank 1 / gap 0.230) |
| IQ1_S | CORRECT-as-faithful (coherence class; not token-exact, see IQ1_S note) |

### 2. Oprius-3.1-1.1B static (llama)

Rungs: Q4_K_M, Q6_K, Q5_K_M, Q3_K_M, Q2_K. VM-only; no laptop re-test.

| Rung | Verdict |
| --- | --- |
| Q4_K_M | CORRECT-with-caveat |
| Q6_K | CORRECT-with-caveat |
| Q5_K_M | CORRECT-with-caveat |
| Q3_K_M | CORRECT-with-caveat |
| Q2_K | CORRECT-with-caveat |

Caveat, all rungs: the model ignores a JSON-only instruction on BOTH
engines; the cross-engine divergence is proven f16 epsilon flips on
a flat distribution - token counts 213=213, peaked probes exact,
thread-count stable. The caveat is a model/comparator property, not
an engine defect.

### 3. Oprius-3.1-1.1B-i1 (llama, 7 rungs)

Rungs: Q4_K_M, Q6_K, Q5_K_M, Q3_K_M, Q2_K, IQ2_M, IQ1_S (file sizes
IQ1_S 270 MB to Q6_K 903 MB). Full ladder re-measured S-032.

| Rung | Verdict |
| --- | --- |
| Q4_K_M | PROVEN / engine-faithful |
| Q6_K | PROVEN / engine-faithful |
| Q5_K_M | PROVEN / engine-faithful |
| Q3_K_M | PROVEN / engine-faithful |
| Q2_K | PROVEN / engine-faithful |
| IQ2_M | PROVEN / engine-faithful (S-032: 43/48 rank-0, 48/48 <=2) |
| IQ1_S | NOT PROVEN by construction (see IQ1_S note) |

Open anomaly: D-03 - IQ1_S t1 step-1 rank 38 / gap 2.432 at a
still-shared context step; carried open for an S-095-pattern
comparator-stability re-check; re-opens as a defect if
comparator-stable.

### 4. Qwen2.5-Coder-3B-Instruct-heretic (qwen2)

Rungs: Q4_K_M, Q8_0 (crown), Q5_K_M, Q6_K, Q3_K_M, Q2_K.

| Rung | Verdict |
| --- | --- |
| Q8_0 | Crown CORRECT; engine optimized 2.88x (decode-once SIMD, VM CPU: 776.88 s -> 455.24 s -> 269.61 s across threading then decode-once stages, identical output at every stage) |
| Q4_K_M | Proven (oracle-proven family rung) |
| Q5_K_M | Proven (oracle-proven family rung) |
| Q6_K | Proven (oracle-proven family rung) |
| Q3_K_M | File degenerate on BOTH engines (file degeneracy, not an engine defect) |
| Q2_K | Engine-faithful by decisive test: both engines fall into the same garbage attractor (dominant tokens "program"/"demon") |

Note: Coder-3B Q8_0 has no direct llama oracle (the file left the
disk before the oracle pass); its correctness rests on exact probes
at every optimization stage, battery coherence, and the
oracle-proven Q4_K_M/Q5_K_M/Q6_K family on the same model.

### 5. Qwen2.5-Coder-7B-Instruct-heretic (qwen2)

Rungs: Q4_K_M (crown), Q3_K_M, Q5_K_M, Q2_K, Q6_K, Q8_0 (Part II).
Matrix S-035.

| Rung | Verdict |
| --- | --- |
| Q4_K_M | Crown CORRECT (S-034: tf-CPU 199/199 rank-0, ids bit-identical to wave crown) |
| Q6_K | tf-CPU 199/199 rank-0 |
| Q5_K_M | tf-CPU 199/199 rank-0 |
| Q3_K_M | tf-CPU 199/199 rank-0 |
| Q2_K | Engine-faithful |
| Q8_0 | Correct but speed-REFUTED (S-150 / court D-11) |

Q8_0 refutation, recorded in full because it is the standing warning
for any Q8_0 baseline: correctness PROVEN (tf-CPU 199/199 rank-0,
fr-CPU bit-identical) but walls ~25x the K rungs (S-035: probe
130.62 s; t1 1167.20, t2 1580.54, t3 1139.23, t4 1234.00 s; RSS
8,158 MB, which also exceeds the wave VM's 7,935 MB total). Root
cause on file (S-036, carried by D-11): gemm_q8_0's fast range
decoded blocks with a scalar per-lane loop into a full-width f32
scratch, unlike the K kinds' width-16 SIMD super-block decode. The
later A-038 SIMD GEMV re-measurement that would close the
refutation was never located in the record; the refutation stands.
Never cite Q8_0 walls as a baseline until a re-measurement closes it.

### 6. L3-8B-Stheno-v3.2 (llama)

Rungs: Q3_K_M (crown), Q4_K_M, Q6_K, Q5_K_M, Q2_K, IQ2_M. Full
ladder S-037.

| Rung | Verdict | tf-CPU rank-0 of 200 |
| --- | --- | ---: |
| Q3_K_M | Crown; PROVEN / engine-faithful | 191 |
| Q4_K_M | PROVEN / engine-faithful | 189 |
| Q6_K | PROVEN / engine-faithful | 189 |
| Q5_K_M | PROVEN / engine-faithful | 188 |
| Q2_K | PROVEN / engine-faithful | 190 |
| IQ2_M | PROVEN | 189 |

Every rung: rank <=2 = 195/200; the single beyond-band step per leg
is the step-0 comparator effect (D-05).

### 7. Ministral-3-3B-Qwen3.8-Max-Reasoning-Distilled-i1 (mistral3, YaRN factor 16)

Rungs: Q6_K, Q5_K_M, Q3_K_M, Q2_K, IQ2_M, IQ1_S, Q4_K_M (probe).
First mistral3 on the platform; tokenizer parity exact (t1 = 174
tokens on both engines).

| Rung | Verdict |
| --- | --- |
| Q6_K | CORRECT |
| Q5_K_M | CORRECT |
| Q3_K_M | CORRECT |
| Q2_K | CORRECT (notably robust at 2 bits) |
| IQ2_M | CORRECT |
| IQ1_S | CORRECT (coherence class applies; see IQ1_S note) |
| Q4_K_M | CORRECT (probe) |

Open gate: YaRN-at-length NEVER exercised (S-104 open). YaRN appears
only as GGUF metadata (factor 16, orig ctx 16384); every battery
prompt is ~174-230 tokens. Short-length correctness stands; length
behaviour is OPEN and may not be cited as capability.

### 8. zen-4b-i1 (qwen3, 7 rungs)

Rungs: Q4_K_M, Q6_K, Q5_K_M, Q3_K_M, Q2_K, IQ2_M, IQ1_S. S-026:
6/7 PROVEN.

| Rung | Verdict |
| --- | --- |
| Q4_K_M | PROVEN |
| Q6_K | PROVEN |
| Q5_K_M | PROVEN |
| Q3_K_M | PROVEN |
| Q2_K | PROVEN |
| IQ2_M | PROVEN (S-026/S-031) |
| IQ1_S | NOT PROVEN by construction (see IQ1_S note) |

Family fixes on record (S-025): qwen3 NeoX (split-half) RoPE pairing
and the no-BOS loader gate; the residual "degeneration" was proven
NOT an engine defect by raw-oracle token parity.

### 9. gemma-4-E2B-it-heretic-v1 Part II (gemma4)

Wave: generation NOT PROVEN on CPU (CUDA-only session by design).
Part II S-039/S-040: CPU forward proven.

| Rung | Verdict |
| --- | --- |
| Q4_K_M | CPU PROVEN (S-039: probe tf-CPU 10/11 rank-0, fr-BOS bit-identical + EOS; mid 111 tok tf 47/48; long 693 tok tf 32/32 rank-0) |
| Q6_K | PROVEN (S-040) |
| Q5_K_M | PROVEN (S-040) |
| Q3_K_M | PROVEN (S-040) |
| IQ2_M | PROVEN (S-040) |
| Q2_K | Parity NOT PROVEN (D-04: no <=2 near-tie band measured; 2-bit degraded class; no defect proven) |
| IQ1_S | NOT PROVEN by construction (third family confirming S-029) |

D-04 is carried open with the same comparator-stability re-check as
D-03, Gemma-4 as the vehicle.

## Cross-site agreement (S-047)

The laptop final sweep covers all nine wave families for the rungs
re-tested in S-026-S-044. Where ids are filed on both sites they
agree: Coder-7B crown and matrix bit-identical to wave ids
(S-034/S-035), SmolLM2 IQ ids bit-identical to the wave fixed build
(S-031), Coder-3B t1 bit-identical to wave-era ids (S-042/S-043);
wall gaps between sites adjudicated as contention/site effects
(D-14). Fresh spot re-verification on Aesir main b4441348 PASSED:
Oprius-i1 Q4_K_M peaked probe ids exactly the S-032/S-043 crown.

## Open items this evidence carries (not capability)

- S-095 / D-01: IQ1_S coherence grading is the designed successor
  measure (transplant T3); the NOT-PROVEN-BY-CONSTRUCTION verdict
  itself is proven.
- D-03 (Oprius-i1 IQ1_S step-1 anomaly) and D-04 (Gemma-4 Q2_K):
  carried open, comparator-stability re-checks named.
- S-104: Ministral YaRN-at-length untested.
- S-150 / D-11: Coder-7B Q8_0 speed refutation stands until a
  re-measurement closes it.
- Not measured, and not to be inferred: SmolLM2 Q4_K_M and Ministral
  laptop rows (VM rows stand); Oprius static laptop re-test;
  Stheno Q8_0 / IQ3_M (not in the laptop store, not run).
