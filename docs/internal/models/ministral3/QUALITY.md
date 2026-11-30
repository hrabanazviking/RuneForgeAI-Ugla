# Ministral-3-3B quality

File under gate: `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf`
(mistralai/Ministral-3-3B-Instruct-2512-GGUF @ eb599d408350,
sha256 9ed150d4...3fc5f8; census in CENSUS.md). Oracle for every
grading row: llama.cpp (build dd6b945) CPU, raw prompt, greedy;
oracle backend is named per row as the family court requires.

## Q4_K_M -- gate verdict: CORRECT (mainstream band, exceeded)

Short matched-token grading (gate driver, teacher-forced on the
oracle's greedy tokens; rank <= 2 with sub-logit gap is the
faithful band, >= 95% required):

| Prompt | Backend | rank-0 | band <= 2 | mean gap | max gap |
|---|---|---|---|---|---|
| P1 prose (20 steps) | Gufo CPU | 19/20 | 20/20 | 0.0145 | 0.289 |
| P1 prose (20 steps) | Gufo GPU | 19/20 | 20/20 | 0.0143 | 0.286 |
| P3 JSON (20 steps) | Gufo CPU | 20/20 | 20/20 | 0.0 | 0.0 |
| P3 JSON (20 steps) | Gufo GPU | 20/20 | 20/20 | 0.0 | 0.0 |

Combined band 80/80 = 100%. The single P1 rank-1 step is a
near-tie (gap 0.29 at the widest), the standing near-tie class.

## S-104 length leg -- ANSWERED: YaRN-at-length is CORRECT

Aesir's open road S-104 (YaRN never exercised beyond ~230 tokens)
was the reason for this slice. Teacher-forcing agreement +
free-running coherence vs the llama.cpp CPU oracle at the SAME
lengths, 48 graded steps per leg, Gufo GPU forward:

| Depth (prompt tokens) | Graded positions | rank-0 | band <= 2 | mean/max gap | free-run agree |
|---|---|---|---|---|---|
| 4096 | 4096-4143 | 48/48 | 48/48 | 0.0 / 0.0 | 48/48, text identical |
| 8192 | 8192-8239 | 48/48 | 48/48 | 0.0 / 0.0 | 48/48, text identical |
| 16336 | 16336-16383 (YaRN boundary) | 48/48 | 48/48 | 0.0 / 0.0 | 48/48, text identical |

Gap 0.0 at every step means the oracle's greedy token was Gufo's
own argmax at all 144 length-leg steps. The boundary leg reaches
position 16383, the last position inside the file's original
context (16384): YaRN's interpolation region is fully exercised
and exact.

CPU cross-check at length: the CPU forward shares LlamaRopeMath
with the GPU path; its frontier after a 192-token prefill matches
the oracle's top-6 order exactly (argmax 9775 = oracle's choice;
logprob -0.167 vs oracle -0.159). A full CPU prefill at 16384 was
NOT run: the CPU forward decodes at ~3-4 s/token (per-token full
dequant), so 16384 tokens is ~15 h of wall time -- stated, not
skipped silently. CPU short-gate rows above are rank-exact.

### The find inside the leg: attention softmax race (FIXED)

The first length run failed outright (band 0/48 at 4096, free-run
degenerate). Bisection (exact to pos ~63, error growing with
position on BOTH Gufo decode and prefill paths; CPU forward exact
at 192; rope kernel unit-exact to pos 16000) isolated the family
attention kernel: its softmax pass let every thread rewrite the
shared score row in place while other threads still read raw
scores for the max/denominator -- a race hidden at short
positions by near-lockstep warps. Pre-fix unit error 4.1e-2 at
pos 127; post-fix <= 7e-8 at every swept position. The fix
(single-writer serial softmax + barrier; denominator re-summed
read-only, adding no shared memory) is in llama_ops.hip with the
regression test llama_attention_kernel_test. SmolLM2's F3 gate
passed under the racy kernel by timing luck; its battery still
passes with the fix (regression suites in M1_RECORD stage 3).

## Admission boundary (honest limits of this gate)

- GPU context cap 16384 positions: the attention kernel keeps
  the score row in dynamic shared memory (max_context x 4 B);
  16384 positions = 65,536 B = the gfx1151 64 KiB workgroup LDS
  limit exactly. At ctx 16448 the launch fails with
  HSA_STATUS_ERROR_INVALID_ALLOCATION (measured). Positions
  beyond 16384 -- where YaRN extrapolation and the file's
  attention-temperature scale (>16384) would engage -- are
  therefore NOT admitted on the GPU path until an online-softmax
  attention kernel lands. The CPU forward has no LDS cap but is
  ~3-4 s/token. Serving this file must cap -c at 16384 (the
  serve default of native 262144 makes the GPU KV cache 55.9 GB,
  allocation fails, and the runner falls back to CPU -- measured;
  with -c 8192 the GPU forward engages).
- Attention temperature: implemented and unit-proven (exactly 1.0
  below the 16384 floor, rising past it), but its active region
  lies beyond the GPU cap above, so it is graded by construction
  + the forward_test synthetic, not by an at-length oracle row.
- Speculative decoding: not applicable to this file/family --
  the artifact carries no draft/MTP tensors and the llama runner
  refuses speculative backends by name (family gate (e),
  load-enforced). Serve timings confirm draft_n 0.

Prior evidence (Aesir, distilled i1 file, different artifact --
context only, rule M-3): Q6_K/Q5_K_M/Q4_K_M/Q3_K_M/Q2_K/IQ2_M
CORRECT, IQ1_S coherence class; tokenizer count parity 174 = 174
on its battery. This gate grades THIS file only.
