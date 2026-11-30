# T1 dense-Qwen3 serving-grade gate — RUNBOOK (prep, Worker B)

Status: PREP. The gate itself runs after Worker A's dense provider
path (branch `yrsa/t1-dense-qwen3`) is banked; this branch rebases
onto that head first. Harness: `tools/gufo/t1_dense_gate.py`
(single file, stdlib only). Results land in
`artifacts/t1-dense-gate/*.json` (one JSON per gate item per rung,
raw command output embedded — every number carries its source).

## Census law (never grade from the lying filename)
| Rung | Artifact file | Truth |
| --- | --- | --- |
| IQ2_XS | `zen-4b.i1-IQ2_XS.gguf` | IQ2_XS x212 genuine |
| IQ2_S | `zen-4b.i1-IQ2_M.gguf` | IQ2_S x176 + IQ3_S x40. The file NAMED IQ2_S holds ZERO IQ2_S |
| IQ3_XXS | `zen-4b.i1-IQ3_XXS.gguf` | IQ3_XXS x108 + IQ2_S x72 + IQ3_S x36 |
Model dir: `~/src/gufo-fixtures-models/zen/` (env `GUFO_GATE_MODEL_DIR`).
No downloads. Side instances only on spare port (default 18399,
env `GUFO_GATE_PORT`); the resident (:11435/:18100/:11445) is never
touched. Benchmarks serialized; check MemAvailable and
`pgrep -af 'ninja|cmake --build'` before heavy runs.

## Harness design — surface choice for (b)
`oracles.cpp` is kernel-level reference math (RMSNorm/RoPE/GEMV),
not a served-logits surface; there is no offline Gufo forward
runner for a GGUF (T2b finding). The only public surface exposing
per-token next-token distributions of a SERVED model is the HTTP
server: `POST /v1/completions` with `temperature: 0` and
`logprobs: 20` (server logprobs support proven by
`tests/cli/logprobs_test.cpp`). So (b) grades the served model over
HTTP against a llama.cpp CPU reference (llama-cli, RAW prompt, no
chat template either side — T2b comparator-artifact lesson).
Logit gap = logprob gap (softmax shift-invariant). Rank = position
of the reference token in the returned top_logprobs; absence from
top-20 is recorded as rank >20, never interpolated. Verdict
classes (Aesir): near-tie band rank <= 2 with sub-logit gap
(|gap| < 1.0) at >= 95% of scored positions = FAITHFUL; anything
else is reported as its measured distribution. Oracle backend is
recorded per row; reference side CPU-only. `gufo bench
--validate-prefill N` runs as a second, in-process signal.

## Commands per rung (RUNG in IQ2_XS IQ2_S IQ3_XXS)
Build first (gate tree, after rebase onto Worker A head):
`cmake --build --preset gpu-test -j 8` then export
`GUFO_GATE_GUFO=$PWD/build/gpu-test/gufo`.

- Reference PPL (any time; CPU only):
  `python3 tools/gufo/t1_dense_gate.py reference-ppl --rung $RUNG`
- (b) `python3 tools/gufo/t1_dense_gate.py grade --rung $RUNG`
- (d) `python3 tools/gufo/t1_dense_gate.py bench-http --rung $RUNG`
- (e) `python3 tools/gufo/t1_dense_gate.py spec-check --rung $RUNG`
- Honest dry-run (pre-dense builds): `... dry-run` — PASSES only
  when every rung records the verbatim blk.0 refusal.

Expected outputs: `grade-b-$RUNG.json` with per-position rank/gap
table + verdict; `bench-d-$RUNG.json` with gufo-bench pp2048/tg128,
HTTP TTFT-derived pp and streamed tg, and the llama.cpp reference
column (pp 403.8 / tg128 27.2 @ ~3300 depth, CPU — conditions
differ from the Gufo column and are stated, not hidden);
`spec-e-$RUNG.json` with the verbatim speculative-surface output.

## (e) verdict wording (fixed; use verbatim in QUALITY.md)
The artifacts carry no MTP/nextn tensors (398 tensors, none), so
MTP cannot engage on them. If the bench speculative surface
refuses/falls back, the verdict is: "speculative == AR: NOT
CHECKED behaviourally on these artifacts — no MTP weights exist
in them for a speculative surface to engage; surface behaviour
recorded verbatim in spec-e-*.json. Route-table evidence (T1b)
stands: MTP verification rides the same kHipQuantDirect resolver
admitted for IQ2_XS/IQ2_S/IQ3_XXS." An == claim may only be made
after an AR-vs-speculative greedy token-equality pass actually
runs on a loadable speculative surface.

## QUALITY.md / BENCHMARKS.md update format (gate run fills)
QUALITY.md, new section `## T1 dense gate — <date>`: one row per
rung: artifact (census truth) | scored positions | rank<=2 % |
median |gap| | verdict class | oracle backends. Plus the (e)
wording above, verbatim. BENCHMARKS.md, new T1-dense table:
Workload | Gufo GPU (this gate) | llama.cpp CPU reference (T1b),
with the conditions-difference note kept.

## Prep self-verification (this branch, pre-dense build 1c95dae3)
- Reference PPL via the harness's own pinned fixture (seed
  sentence x45, llama-perplexity -c 512, CPU): IQ2_XS 1.0032
  +/- 0.00074; IQ2_S (IQ2_M file) 1.0027 +/- 0.00034; IQ3_XXS
  1.0155 +/- 0.01407. Same band and ordering as the banked T1b
  numbers (1.0085 / 1.0106 / 1.0244); NOT identical because T1b's
  text was never pinned — the harness pins its own fixture so the
  gate run is reproducible. Raw JSON:
  `docs/internal/models/qwen3.8-27b/t1-dense-gate-prep/reference-ppl-*.json (copies of the harness output)`.
- Dry-run vs the gpu-test build of 1c95dae3: all three rungs fail
  at model creation with the verbatim `Unexpected Qwen layer kind
  at blk.0: expected Gated DeltaNet` — the harness detects the
  wall rather than papering over it. `docs/internal/models/qwen3.8-27b/t1-dense-gate-prep/dry-run.json`.
  Side port verified clear afterwards; no ghost processes.

## IQ2_S re-grade (2026-11-30, Worker R)

Subcommand `regrade` (added on branch `yrsa/iq2s-regrade`; the
original subcommands above are unchanged): teacher-forced grading
of genuine IQ2_S (IQ2_M file) on the multi-prompt non-attractor
fixture `artifacts/iq2s-regrade/fixture.json` (design, prompts,
reference provenance and rejected looping candidates recorded in
the file itself). Run: build gpu-test, then
`GUFO_GATE_GUFO=$PWD/build/gpu-test/gufo GUFO_GATE_HOST=127.0.0.1 GUFO_GATE_PORT=18399 python3 tools/gufo/t1_dense_gate.py regrade --rung IQ2_S --fixture artifacts/iq2s-regrade/fixture.json --out artifacts/iq2s-regrade`.
Result: 602 scored positions, 587 in band (97.5%), verdict FAITHFUL
(revised) — see QUALITY.md's IQ2_S re-grade section; evidence copies
in `iq2s-regrade/` beside QUALITY.md.
