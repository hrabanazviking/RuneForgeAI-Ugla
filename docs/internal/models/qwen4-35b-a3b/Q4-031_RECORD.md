# Q4-031 Split-prefill bit identity

**Pass on gfx1151, December 15, 2026.** All 15 splits of “The capital of France is” produced the same final FP32 logits as one uninterrupted prefill. Across 3,724,800 comparisons, zero logits differed by even one bit.

## Engine path

The fork at `6c13ec7f5f0acb05b495994df267feb14e3ad6bc` loaded `/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf` once with the 35B-A3B traits and `OpsForHidden(2048)`. The engine tokenized the raw prompt as `760 6511 314 9338 369`. Context and single-pass capacity were both 4,096 tokens. MTP and DFlash2 were off.

Q4-029 used `reference_probe` for CPU steps and a separate GPU probe for direct executor calls. Here the harness created a fresh autoregressive engine session for each schedule. Each call to `Session::Sync` supplied the cumulative prefix and the next chunk as an n-gram read hint. For example, `2+3` synced the first two tokens, then all five on the same session. The harness checked the retained tokens and position after each call.

In `src/families/qwen/qwen4exp_engine/engine.cpp`, `SyncImpl` keeps the matching prefix and passes only the extension to `Feed`. Each extension fit in one `Executor::Forward` call with `kPrefill` and one output row, including single-token chunks. Separate calls forced pass boundaries. A `SyncThrough` checkpoint can fall inside one pass.

## Results

Each mask selects a subset of the four gaps between tokens. Bit 0 cuts after token 1, through bit 3 after token 4. Chunk lengths appear in execution order. For each split, `compare.py` compared all 248,320 words of the final `Session::Logits()` dump against `rows/m0_5.f32` as unsigned 32-bit integers.

| Mask | Tokens per pass | Differing final logits |
| --- | --- | ---: |
| `m0` | `5` | Control |
| `m1` | `1+4` | 0 |
| `m2` | `2+3` | 0 |
| `m3` | `1+1+3` | 0 |
| `m4` | `3+2` | 0 |
| `m5` | `1+2+2` | 0 |
| `m6` | `2+1+2` | 0 |
| `m7` | `1+1+1+2` | 0 |
| `m8` | `4+1` | 0 |
| `m9` | `1+3+1` | 0 |
| `m10` | `2+2+1` | 0 |
| `m11` | `1+1+2+1` | 0 |
| `m12` | `3+1+1` | 0 |
| `m13` | `1+2+1+1` | 0 |
| `m14` | `2+1+1+1` | 0 |
| `m15` | `1+1+1+1+1` | 0 |

Every final row had SHA-256 `d17f5e7d08381e8bf814f8c6a3fdd4476a96efbe231159336bcfb0aa3666caf1`. A second unsplit session reproduced the control. Each of the 32 intermediate rows matched a separate one-pass prefill of the same prefix. All 53 dumped rows were finite (`rows.log`, lines 1–79).

This covers every partition of this five-token prompt on one model load. The prompt stayed below the 2,048-token sparse selection threshold. Longer contexts, automatic pass sizing under load, checkpoint restore, decode, internal state identity and agreement with a reference model remain untested by this gate.

## Evidence and neighbours

Bench files live in `~/src/gufo-f16-bench/qwen4/q4-031/`. The Nix dev shell built the neighbour targets and the bench-only `split.cpp` probe with `gpu-test` and `-j 8` (`neighbour_build.log`, `build.log`). Reconfiguring cleared the temporary `split.cmake` include (`restore.log`). Both GPU runs held `~/src/.gufo-sr-gpu.lock`. To recheck the dumps from the bench directory, run `python3 compare.py rows`.

`ctest --test-dir build/gpu-test -R qwen4exp --output-on-failure` passed all 18 tests in 124.62 s with no skips (`neighbours.log`, exit 0). `GUFO_QWEN4_GGUF` pointed to the model above and `GUFO_QWEN4_CORRUPT_DIR` to `~/src/gufo-f16-bench/qwen4/q4-013/corrupt`. `LastTest.log` confirms the real-file and corrupted-copy admission checks and all 12 engine session checks ran.
