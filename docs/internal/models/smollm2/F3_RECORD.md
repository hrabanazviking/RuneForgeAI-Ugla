# F3 record -- llama family forward + decode routes + admission gate (2026-11-30)

Slice F3 of the Gufo forward-work campaign, on F2's binding
(branch `yrsa/llama-family-f2` @ 293fd691). Branch
`yrsa/llama-family-f3`. gufo-resident was never touched; the only
server run was a llama.cpp oracle on spare port 18099, torn down
(port verified clear after).

## Stage 1 -- llama-owned decode routes (DONE, CPU surface)

**Boundary-law determination (the brief's open question).** The
extension-isolation gates bar the llama extension from including or
linking the qwen family's `hip_common`: family libraries are claimed
by their owning extension's manifest, and llama's manifest claims
only `gufo_llama_config` (F1/F2 gate history). So the qwen HIP
decoder instantiations are NOT shareable at the forward layer
either. What the tree shares by design is core's CPU dequant library
behind the public boundary header
`<gufo/ext/experimental/ggml_dequant.hpp>` -- the canonical CPU
oracle the qwen tranches proved their GPU decoders against. F3
therefore built the family's OWN route table
(`src/models/llama/routes.{hpp,cpp}`) over that public surface:

- Admission set = the 19 types core's `DequantizeRow` covers and the
  F2 binder admits (F32, F16, BF16, Q8_0, Q8_K, Q2_K, Q3_K, Q4_K,
  Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
  IQ4_NL, IQ4_XS). Every bound type in both pinned files is admitted:
  the binding report's `types_without_llama_decode_route` is now
  EMPTY for both files. Anything outside the set is refused by name
  (Q4_0 probe in the test) -- fail closed, no default decode.
- Prefill runs the same dequant route row-by-row (dequantize-then-
  GEMV in fp32/fp64-accumulated dots): the dense pattern's dequant-
  fallback analogue. There is no native prefill kernel claim.
- **GPU (HIP) decode routes are NOT admitted for any type.**
  `LlamaHasGpuDecodeRoute` returns false for every type and the new
  report field `types_without_llama_gpu_route` lists every bound
  type. Building the family's own HIP route table + Sub16-class
  decoders remains the family's largest open item (below).
- Parity (T1a pattern, `llama_routes_test`, real rows from both
  pinned files): route decode vs the per-type core decoder called
  directly -- ELEMENT-EXACT (memcmp) on probed rows of the Q5_K
  embedding, IQ2_S/IQ3_S (IQ2_M file) and IQ1_S/IQ2_XXS/Q2_K (IQ1_S
  file) projections, and the F32 output norm, in both files.
- Bug found by the forward test's first run and fixed (Law 5):
  core's `QuantizedRowBytes` returns 0 for the unquantized types
  (F32/F16/BF16 rows are plain element arrays); the route now sizes
  those rows itself.

**Rule L-5, second half -- CLOSED.** The Q5_K embedding path is
proven end-to-end on real rows from BOTH pinned files:
`LlamaEmbedToken` output is element-exact against a direct
`DequantizeQ5_K` of the raw mapped row (token 12345 probed), rows
are non-zero, distinct tokens give distinct rows (no `<unk>`
collapse), out-of-range tokens refuse. The tied LM head runs through
the same Q5_K route (it IS the embedding tensor), so the head path
carries the same proof.

## Stage 2 -- forward (DONE, CPU surface)

`src/models/llama/forward.{hpp,cpp}` -- `LlamaForward`: prefill,
single-token decode, and continuation over ONE shared per-token path
(KV cache grows causally; continuation exact by construction).
Dense stack from file metadata only (rule L-4): RMS norms (file
epsilon), plain-width non-gated attention with GQA head mapping,
SwiGLU FFN, tied-or-own output head, plain attention KV (interval-
free stack, no recurrent state). Geometry of the pinned files:
2048 hidden / 24 layers / 32 heads / 32 KV heads / head_dim 64 /
ffn 8192 / ctx 8192 / theta 130000 / rotary 64.

**head_dim 64 RUNS.** The attention is shape-generic host code with
no dispatch table -- there is no {128,256}-only silent no-op to
fall through. Silent-no-op audit (`llama_forward_test`, checklist
item 3): synthetic head_dim-64 stack -- hidden states non-zero;
the same token at a different position / after a different prefix
produces a hidden state differing by max-abs 3.48 (threshold 1e-3);
prefill-vs-continuation bisect cosine = 1.0, max-abs = 0.0;
greedy argmax deterministic across reruns; context overflow
refuses by name and appends nothing.

**RoPE pairing -- the slice's real bug, found by the gate and fixed
(Law 5).** First gate run used split-half (NeoX) pairing per the
dossier's Aesir-side note and FAILED the band hard (P1 band 75%,
P3 53.8%, step-0 runner-up tokens entirely wrong). The bisect
(step-0 top-5 vs the oracle, three pairing variants) was decisive:

| Pairing | top-1 | top-2 (oracle: 933 @ -2.449) | other oracle top-5 in place |
|---|---|---|---|
| NeoX split-half | 7042 @ -0.469 | 260 @ -2.941 (wrong token) | none |
| none | 7042 @ -0.851 | 260 @ -2.768 (wrong token) | none |
| interleaved (2i, 2i+1) | 7042 @ -1.237 | 933 @ -2.438 (matches) | 637, 24770 in place |

The GGUF Q/K layout this family consumes is the classic interleaved
form; Aesir's NeoX note described Aesir's engine-side convention,
not this file's tensor layout. Production pairing is now
interleaved, with the bisect table cited in forward.cpp. After the
fix the same battery passes outright (Stage 3). Lesson filed for
the family: **rope pairing is a per-file-layout fact, proven
against the oracle's distribution, never inherited from a dossier
sentence.**

**Driver boundary (honest).** The claim path's text driver still
refuses by name (extension.cpp): the file's gpt2 BPE tokenizer
(pre=smollm) has no proven parity corpus in Gufo's tokenizer layer
yet (F1 open risk), and shipping an unproven tokenizer would
grade the wrong input silently. The forward is exercised through
the tests and the gate harness on oracle-supplied token ids.

## Stage 3 -- the five-part admission gate on SmolLM2

Harness: `LlamaForward` driven on token ids from the llama.cpp
oracle (`llama-server` build dd6b945, `-ngl 0`, RAW prompts --
never template-rendered, rule L-7; oracle backend per row:
llama.cpp on this machine). Prompts, recorded verbatim: P1 =
"The capital of France is" (the campaign battery prompt, T2);
P3 = "Output a JSON object with keys \"city\" and \"country\" for
the location of the Eiffel Tower. JSON:".

(a) **Census -- RE-VERIFIED.** sha256 of both on-disk files match
the F1/T3 pins exactly (IQ2_M 71b43b8b..., IQ1_S ba83f02c...);
binding reconciles 218/218 on both with the F1 census histograms.

(b) **Matched-token grading.**
- IQ2_M (band: >=95% of teacher-forced steps at rank <=2 with
  sub-logit gap, Aesir's PROVEN-faithful class for this rung):
  P1, 20 steps: rank-0 18/20, band 20/20, mean gap 0.022, max gap
  0.408. P3, 13 steps: rank-0 13/13 (token-exact incl. EOS), band
  13/13. Combined: **band 33/33 = 100% -- PASS.** Free-running
  greedy on P1: " Paris.\nThe capital of France is Paris." x2 --
  coherent factual loop (the file's own raw greedy class).
- IQ1_S (T3 coherence measure ONLY; token-exact not demanded,
  D-01): reference (llama.cpp, same file, P1, greedy) generated
  " often described as the while; the former is often described as
  part of the following description." + EOS -- T3's filed class
  (their byte-filed sample opens identically: " often described as
  the whilekditionallydevasedef, but thedevisedasdevende,
  although)."). Gufo generated " theateau, but the same as
  above." + EOS (13 tokens): sentence-shaped, degraded token
  blend, clean stop -- **the same behaviour class. Verdict:
  COHERENCE-FAITHFUL** (dequant bit-exactness for this file was
  banked by T2/T3: 1.71B elements, max diff 0; first-token
  divergence from the reference is the rung's known D-01 property
  -- ggml's own CPU and CUDA kernels disagree at step 1).

(c) **QUALITY.md** -- per-rung entries for both files, failures
(the NeoX first run) kept visible.

(d) **HTTP pp2048/tg128 -- TODO, not run.** No serve path exists
for llama yet: the text driver refuses by name pending the
tokenizer parity corpus (above), so there is no side instance to
bench. The in-process CPU numbers and the llama.cpp reference
column are in BENCHMARKS.md / BASELINE.md; an HTTP number is
never stated without the serve path existing.

(e) **Speculative == AR -- NOT APPLICABLE, with evidence.** The
218-tensor census of both files contains no MTP or draft tensors
(no `mtp`, `nextn`, or draft-named tensor in CENSUS.md's full
listing), and the files carry no draft model. No speculative mode
is admissible for these artifacts; the fixed verdict is recorded
rather than the check being silently skipped (runbook pattern).

## Battery

cpu-test preset, ctest -R 'llama|qwen_probe|qwen_config': 6/6
passed (llama_probe_test, llama_weights_test -- updated: CPU route
gap now asserted closed, GPU gap asserted named -- llama_routes_
test, llama_forward_test, plus neighbours qwen_probe_test and
qwen_config_test), with the env-gated real-artifact legs active on
both pinned files. Repository gates: generate-infrastructure PASS,
check-extension-isolation (model-core-includes, family graph,
target ownership) PASS, check-docs PASS (285 files, 921 links).
Note: tree-wide check-format shows pre-existing drift in files
this slice does not own (clang-format version skew vs the F1/F2
bank); the slice's own files were formatted, others left alone.

## What remains for the family (F4+ inheritance)

1. **GPU (HIP) decode routes** -- the family's own hip_common route
   table + Sub16-class decoders for the 7 pinned-file types, each
   bit-exact vs the CPU oracle on the T1a pattern; prefill GEMM;
   the head_dim-64 attention kernel question moves there (the CPU
   path has no dispatch restriction; a HIP graph-decode kernel
   must extend its dispatch set to 64 with the same bisect proof).
2. **Tokenizer** -- gpt2 BPE (pre=smollm) implementation + parity
   corpus vs llama.cpp /tokenize on an edge battery (trailing-
   newline class first), then the text driver + chat template
   (the file's own template, byte-exact) for the serve path.
3. **Gate part (d)** -- HTTP pp2048/tg128 through a side instance
   once (2) lands, with the llama.cpp reference column.
4. **Speed** -- the CPU baseline's named pockets (BASELINE.md):
   per-token full dequant, scalar fp64 dots, single thread. A
   materialized-dequant cache is the cheap CPU win; the HIP road
   in (1) is the real one.
5. **Mistral delta (separate later slice, unchanged):** mistral3
   config/rope/tokenizer deltas + the mandatory YaRN length leg
   (S-104).
