# T2 IQ fixture gate record

Corpus: `tests/fixtures/iq/` (design, pins and histograms in its
`FIXTURES.md`). Design adopted from Project Aesir's A-046 quant census.
Gate run 2026-11-30 on purpleraider against the fork at e4a8857b +
this slice's test harness.

## Grading surface

Gufo has no llama-architecture forward runner (its model families are
Qwen, DeepSeek, etc.), so the lightest real Gufo CPU surface for this
corpus is the one the IQ work is built on: the GGUF reader
(`src/core/gguf_reader.cpp`) plus the CPU dequant oracle
(`gufo::quant::DequantizeRow`, `src/core/quant/ggml_dequant.cpp`). The
harness is `tests/quality/iq_fixture_gate_test.cpp`, registered in
ctest as `iq_fixture_gate_test` (structural mode). The parity grade ran
through `tests/fixtures/iq/run_gate.sh`: for each file, llama.cpp's own
F32 conversion (`llama-quantize --allow-requantize <file> <ref> F32`,
i.e. ggml's `dequantize_row_*` applied by the tool) is the reference,
and every element Gufo dequantizes is compared against it.

Build note: the gate binary for this run was compiled from the
unmodified worktree sources (gguf_reader.cpp, ggml_dequant.cpp,
mapped_file.cpp, and the Rust gguf parser built with
`cargo build --profile release` in src/core/rust) with the system
toolchain, because the project's Nix devshell compiles its ROCm
toolchain from source in this environment. The neighbouring
`ggml_dequant_test` was built the same way and passes (exit 0). The
ctest registration is the CI road for the same test.

## Gate 1 — structural + dequant sanity (all 18 committed rungs)

Every file loads through Gufo's reader; every row of every quantized
tensor dequantizes successfully to finite values; every synth512 file
contains genuine tensors of its rung type per its parsed histogram
(IQ2_S rung: IQ2_XS, per llama.cpp's recipe — see FIXTURES.md).
**Result: PASS** (18/18 files; per-file quant row/element counts in the
gate log, e.g. synth512 rungs 10,240 rows / 5,767,168 elements each,
stories rungs 3,704 rows / 237,056 elements each).

## Gate 2 — dequant parity vs the ggml reference (all 20 files)

Tolerance: |diff| <= 1e-4 + 1e-5*|ref| per element. **Every file came
back bit-exact: max_abs_diff = 0, exact = elements, over_tol = 0.**

| File | Tensors compared | Elements | Exact | Max abs diff |
|---|---|---|---|---|
| stories260K.IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_NL / IQ4_XS (each) | 32 | 237,056 | 237,056 | 0 |
| synth512.IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_NL / IQ4_XS (each) | 16 | 5,767,168 | 5,767,168 | 0 |
| SmolLM2-1.7B-heretic i1-IQ2_M (real file) | 169 | 1,711,276,032 | 1,711,276,032 | 0 |
| SmolLM2-1.7B-heretic i1-IQ1_S (real file) | 169 | 1,711,276,032 | 1,711,276,032 | 0 |

## Gate 3 — generation grades (llama.cpp reference, raw prompt)

llama-cli, greedy (temp 0, seed 42), prompt fed raw via the
pass-through template in tests/fixtures/iq/raw_template.jinja (this
build's llama-cli otherwise wraps prompts in a default chat template —
a comparator artifact; with the raw road the F16 oracle generates
" the park with his mom. They saw a big box with", ids
[265, 282, 295, 433, 335, 345, 357, 426, 342, 394, 261, 370, 268, 414,
444, 335]).

Fixture A, first-16 greedy ids vs the pinned F16 oracle:

| Rung | Match | Generated text |
|---|---|---|
| IQ1_S | 12/16 | " the park with his mom. They saw a big, red b" |
| IQ1_M | 12/16 | " the park with his mom. They saw a big, red b" |
| IQ2_XXS | 12/16 | " the park with his mom. They saw a big, red b" |
| IQ2_XS | 12/16 | " the park with his mom. They saw a big, red b" |
| IQ2_S | 14/16 | " the park with his mom. He saw a big box of" |
| IQ3_XXS | 14/16 | " the park with his mom. He saw a big box of" |
| IQ3_S | 14/16 | " the park with his mom. He saw a big box of" |
| IQ4_NL | 14/16 | " the park with his mom. He saw a big box of" |
| IQ4_XS | 14/16 | " the park with his mom. He saw a big box of" |

Drift on a 260K-param toy at low bit-width is quantization error,
recorded as match counts in A-046 style (their census band across
recipes was 4/16..16/16).

Real files, prompt "The capital of France is", 32 greedy tokens:

- i1-IQ2_M: ids begin [7042, 30, 198, 198, 17872, 42, ...], text
  " Paris.\n\nQuestion:\n\nWhat is the capital of France?\n\nAnswer:"
  — correct, coherent, self-terminates (EOS at position 20).
- i1-IQ1_S: text " often described as the whilekditionallydevasedef,
  but thedevisedasdevende, although)." Second sample (prompt "The city
  of Paris is known for"): " her, heckless, butt-rariousale, and is
  not known enough, but enough to be shown.)" — sentence-shaped,
  locally word-like, semantically degraded: characteristic 1-bit-class
  output at 1.56 bpw.

## Verdicts

- **IQ2_M-class mixes: FAITHFUL.** Gufo's CPU dequant reproduces the
  ggml reference bit-for-bit on all 169 quantized tensors
  (1,711,276,032 elements) of the real IQ2_M file — stronger than the
  near-tie band (rank <= 2, sub-logit gap) the class requires at the
  forward surface; the reference generation on the same file is
  coherent and correct.
- **IQ1_S: COHERENCE class.** Gufo's CPU dequant is likewise bit-exact
  on the real IQ1_S file, so Gufo's path reproduces ggml's IQ1_S values
  exactly; generation-level token exactness is not expected and is not
  demanded (even ggml's own CPU and CUDA IQ1_S kernels disagree). The
  reference generation is 1-bit-class output as sampled above.
- **Fixture A rungs: ADOPTED as loader/fallback smoke + drift record**
  (histograms and caveat in FIXTURES.md; Gufo dequant bit-exact on all
  nine; llama.cpp drift 12/16..14/16 vs the F16 oracle).
- **Fixture B rungs: ADOPTED as genuine-tensor fixtures** (parsed
  histograms prove genuine rung tensors in every file; Gufo dequant
  bit-exact on all nine).

The corpus reproduces Aesir's verdict classes on Gufo's existing CPU
path. **T2 proof gate: PASS.**
