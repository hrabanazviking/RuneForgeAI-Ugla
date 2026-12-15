# Q4-033 PLE n-gram reader

On December 15, 2026, the reader served **178 rows from 86 distinct IDs** in the Heretic GGUF. All **22,784 FP32 values** matched the independent decoder bit for bit. This gate covers row retrieval and decoding. Later Phase 4 slices own PLE use in the forward pass.

## Port and split-row gate

On fork base `2ada35dc`, `cmp` passed against upstream `3a21d3c3` for every file below (`cmp.log`).

| Directory | Files | Change |
| --- | --- | --- |
| `src/families/qwen/qwen4exp_model/` | `ngram.cpp`, `ngram.hpp`, `ngram_remainder.hpp` | Already built with Q4-023 |
| `src/families/qwen/qwen4exp_engine/` | `weight_source.cpp`, `weight_source.hpp` | Already present |
| `tests/families/qwen/qwen4exp/` | `ngram_test.cpp` | Ported verbatim in Q4-033 |

The test directory’s `CMakeLists.txt` registers `qwen4exp_ngram_test` as `qwen4exp.ngram` against the host model library. A build-tree copy of `src/core/platform/fs.hpp` provides the pinned include path `src/platform/os/fs.hpp`. The parent includes this directory in HIP builds.

The pinned test passed in 0.54 s. Its `TestReaderRows` fixture stores scales and payloads separately. The `OpenEncoded` callback reassembles each row. The test checks decoded values, duplicate requests, cache reuse, output guards, invalid arguments, out-of-range IDs and recovery after a failed read. Heretic stores contiguous rows in one shard, so it has no physical split-row boundary.

## Real-table spot check

The bench probe opened `/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf` through `CreateGgufWeightSource`, `BindTrunk` and `Ngram`. The Q8_0 tensor `per_layer_token_embd.weight` starts at byte 559,770,848. Its 160,003,584 rows × 128 columns hold 20,480,458,752 elements in 21,760,487,424 bytes. The 16 head ranges cover 160,003,086 rows, leaving 498 additional file rows.

The sample includes IDs 0–3 and 160,003,580–160,003,583, every interior 1/32 division of the table, both ends of every head, the first extra row (160,003,086), and rows around each 4 GiB increment from the tensor start. Each gather repeats IDs 0, 80,001,792 and 160,003,583. The reader rejected ID 160,003,584.

| Gather | Served | File reads | Cache hits | Duplicate copies |
| --- | ---: | ---: | ---: | ---: |
| First | 89 | 86 | 0 | 3 |
| Reversed | 89 | 0 | 86 | 3 |

File reads may hit the OS page cache. The Python oracle independently parsed the GGUF directory, found the same offset and read 136 bytes per requested ID. It decoded each of four blocks as one little-endian FP16 scale times 32 signed bytes and compared packed FP32 bytes. All 178 rows contained nonzero values. Across 11,008 distinct row and column pairs and 22,784 comparisons including repeats, there were **0 mismatched rows and 0 mismatched floats**.

## Verification

The Nix `gpu-test` build passed. After restoring the preset, the GPU-locked `ctest --test-dir build/gpu-test -R qwen4exp --output-on-failure` run passed **19/19** in 120.88 s with `GUFO_QWEN4_GGUF` set to Heretic and `GUFO_QWEN4_CORRUPT_DIR` pointing to the Q4-013 fixtures.

The shared formatting check failed on 138 files, all unchanged from `2ada35dc`. The pinned test passed the isolated Nix clang-format check.

Evidence lives in `~/src/gufo-f16-bench/qwen4/q4-033/`. See `rows.log` for every row ID and counter, `rows.bin` for the served floats, and `rows.cpp` and `oracle.py` for the probe and decoder. The build and checks are in `build.log`, `restore.log`, `neighbours.log`, `LastTest.log`, `format.log` and `format_scope.log`.

The docs check reproduced the three public-page errors from Q4-032 (`docs_check.log`). The Qwen4 page links to missing `BENCHMARKS.md` and `QUALITY.md` files and lacks an index entry. The check reported no error in this record.
