# T2 IQ fixture corpus (A-046-style)

IQ-family fidelity fixtures for Gufo's CPU dequant path, adopted from Project
Aesir's A-046 quant census design (docs/bench/A046_QUANT_CENSUS.md in the
Aesir repo, read-only source). Scope: the IQ family only — rungs IQ1_S,
IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS. K/legacy
rungs are already covered elsewhere in the fork.

The gate that grades this corpus is `tests/quality/iq_fixture_gate_test.cpp`
(structural + dequant sanity in ctest; `--parity` mode for the recorded
proof gate, driven by `run_gate.sh` in this directory). The recorded gate
results live in `docs/internal/models/qwen3.8-27b/T2_IQ_FIXTURE_GATE.md`.

## Fixture A — stories260K (real model, fallback mix)

`stories260K.F16.gguf` (committed here) is the pinned base, re-quantized
with llama.cpp `llama-quantize` into every IQ file_type recipe
(`stories260K.<RUNG>.gguf`, committed here).

| Field | Value |
|---|---|
| Repo | `shibatch/stories-converted` |
| Revision | `4724c9612ac3278f58aa2dbd4d79457e2672247d` |
| File | `stories260K.F16.gguf` (601,248 B) |
| sha256 | `57a81ed1c8b032ba29319eae80c3e568dbb5a16ce665a09da1a0efe2e4eb69e3` |

**Fallback caveat (recorded, not hidden):** on this model's 288-wide
geometry, llama.cpp's recipes cannot place grid-IQ tensors (they need
K divisible by 256). All nine stories IQ files therefore contain the
fallback mix — IQ4_NL + Q4_0 + Q8_0 tensors beside F16/F32 — and **no**
genuine IQ1/IQ2/IQ3 tensors. These files smoke the loader and the fallback
tensor mix, exactly the role A-046 assigns Fixture A. Parsed histograms
(proven with `gguf_hist.py`, never assumed from file names):

| File | Histogram (48 tensors each) |
|---|---|
| stories260K.IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS | F16=5, F32=11, IQ4_NL=25, Q4_0=6, Q8_0=1 |
| stories260K.IQ2_S / IQ3_XXS / IQ3_S / IQ4_NL / IQ4_XS | F16=5, F32=11, IQ4_NL=31, Q8_0=1 |

## Fixture B — synth512 (genuine tensors)

Synthetic 2-layer llama GGUF: embedding 512, ffn 1024, heads 8, vocab 512,
the stories tokenizer copied from the pinned base, seeded random weights
(numpy seed 42). Built by `build_synth512.py` (writes
`synth512.F32.gguf`, 23,091,520 B, into the models directory — too large
to commit; regenerate it deterministically with the script). All rows are
512/1024 wide (divisible by 256), so `llama-quantize` places genuine
target-type tensors in every file (`synth512.<RUNG>.gguf`, committed here).
Parsed histograms (21 tensors each):

| File | Histogram |
|---|---|
| synth512.IQ1_S | F32=5, IQ1_S=10, IQ2_XXS=2, Q2_K=3, Q5_K=1 |
| synth512.IQ1_M | F32=5, IQ1_M=10, IQ2_XXS=2, Q2_K=3, Q5_K=1 |
| synth512.IQ2_XXS | F32=5, IQ2_XXS=12, Q2_K=3, Q5_K=1 |
| synth512.IQ2_XS | F32=5, IQ2_XS=12, Q2_K=3, Q5_K=1 |
| synth512.IQ2_S | F32=5, IQ2_XS=10, IQ3_S=5, Q5_K=1 (llama.cpp's IQ2_S recipe: IQ2_XS matrices + IQ3_S embedding — the same mix A-046 C-024 records) |
| synth512.IQ3_XXS | F32=5, IQ3_XXS=8, IQ2_S=4, IQ3_S=3, Q5_K=1 |
| synth512.IQ3_S | F32=5, IQ3_S=15, Q6_K=1 |
| synth512.IQ4_NL | F32=5, IQ4_NL=15, Q6_K=1 |
| synth512.IQ4_XS | F32=5, IQ4_XS=15, Q6_K=1 |

## Real-file fixtures (mixed-type discipline)

Real quant files are mixed-type; two pinned i1 GGUFs of
SmolLM2-1.7B-Instruct-heretic cover the production mixes. They are **not**
committed (600 MB class); they live in `~/src/gufo-fixtures-models/` on the
build machine. Fetch from Hugging Face at the pinned revision and verify
size + full sha256 before use — a mismatch means stop.

| Field | Value |
|---|---|
| Repo | `mradermacher/SmolLM2-1.7B-Instruct-heretic-i1-GGUF` |
| Revision | `a8f47ee57219692c133d28e1dfccc9d9168c8494` |
| `SmolLM2-1.7B-Instruct-heretic.i1-IQ2_M.gguf` | 614,815,872 B, sha256 `71b43b8bdfa92496df78834484393ade3199d8ec0c74a38849a593a27cddad9d` |
| `SmolLM2-1.7B-Instruct-heretic.i1-IQ1_S.gguf` | 412,309,632 B, sha256 `ba83f02cffb22ff1d7f93d57b4276d187e8159f3e54e2154fc03ca2864e16559` |

Parsed histograms (218 tensors each):

| File | Histogram |
|---|---|
| i1-IQ2_M | F32=49, IQ2_S=117, IQ3_S=51, Q5_K=1 |
| i1-IQ1_S | F32=49, IQ1_S=117, IQ2_XXS=24, Q2_K=27, Q5_K=1 |

## Importance matrices

`llama-quantize` requires an imatrix for the IQ1/IQ2 family and the pinned
llama.cpp build tree ships no `llama-imatrix` binary. `build_imatrix.py`
writes a synthetic **uniform** imatrix (in_sum2 = 1.0, counts = 1 per weight
tensor) in the exact GGUF layout llama.cpp's `common/imatrix-loader.cpp`
reads; `stories260K.imatrix.gguf` and `synth512.imatrix.gguf` are
committed here. Uniform importance is sufficient for this corpus: the
fixtures exercise tensor types and dequant fidelity, not quantization
quality tuning.

## Regeneration

```sh
export GUFO_FIXTURE_MODELS=~/src/gufo-fixtures-models   # pinned files live here
python3 build_synth512.py                               # synth512.F32.gguf (seed 42)
python3 build_imatrix.py $GUFO_FIXTURE_MODELS/synth512.F32.gguf $GUFO_FIXTURE_MODELS/synth512.imatrix.gguf
python3 build_imatrix.py stories260K.F16.gguf $GUFO_FIXTURE_MODELS/stories260K.imatrix.gguf
for t in IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_NL IQ4_XS; do
  llama-quantize --imatrix $GUFO_FIXTURE_MODELS/stories260K.imatrix.gguf stories260K.F16.gguf stories260K.$t.gguf $t
  llama-quantize --imatrix $GUFO_FIXTURE_MODELS/synth512.imatrix.gguf $GUFO_FIXTURE_MODELS/synth512.F32.gguf synth512.$t.gguf $t
done
python3 gguf_hist.py *.gguf   # verify histograms before trusting any file
```

Generation-side grading used llama-cli with `raw_template.jinja` (a
pass-through chat template committed here) so the prompt reaches the model
raw — no chat template, no added BOS beyond the tokenizer's own. This
build's llama-cli otherwise wraps prompts in a default `<|im_start|>`
template, which is a comparator artifact, not an oracle.
