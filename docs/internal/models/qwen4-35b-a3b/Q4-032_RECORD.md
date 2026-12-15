# Q4-032 Greedy generation on Heretic

**Phase 3 passed on gfx1151, December 15, 2026.** The first run produced a coherent continuation. The engine and the teacher-forced FP32 reference agreed on **63/64 next tokens (98.4375%)**. This was the only generation run.

## First continuation

The raw prompt was `The capital of France is`. The following 314 bytes are the continuation, including its leading space. The saved text ends immediately after `is`.

```text
 Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Lisbon. The capital of the Netherlands is Amsterdam. The capital of Belgium is Brussels. The capital of Switzerland is Bern. The capital of Austria is Vienna. The capital of Greece is
```

The model completes the prompt with Paris, then lists other European countries and their capitals. The repeated sentence pattern is grammatical and stays on topic. The fixed 64-token budget cuts off the sentence about Greece. Neither stop ID (248044 or 248046) appeared.

## Generation and grading

At `6cc0de0049baebb17de308a9cf84bc04fb79b481`, the bench harness loaded `/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf` with the 35B-A3B traits and `OpsForHidden(2048)`. It opened one fresh autoregressive session with a 4,096-token context, MTP and DFlash2 off. `Session::Sync` prefilled `760 6511 314 9338 369` once. Each step saved all 248,320 logits, chose the first maximum and appended that ID through `Session::Evaluate` in decode mode. The harness checked session position and token history after every append.

For **teacher forcing**, Q4-029’s FP32 CPU probe took all 69 IDs via `--tokens` with `--generate 0`. Both implementations saw the same prefix at each decision. Zero-based CPU rows 4–67 predict generated tokens 1–64. Rows 0–3 predict prompt tokens. Row 68 predicts beyond the budget. The scorer verified every CPU input and every engine argmax against the saved IDs.

The only disagreement came at step 6 after “Paris. The capital of”. The engine preferred Germany (9564) over Spain (17163) by 0.158006668 logits. FP32 preferred Spain over Germany by 0.0335350037. Each ranked the other choice second. FP32 then consumed Germany and agreed on all 58 remaining decisions.

## Logit differences

All 15,892,480 logit pairs were finite. Four pairs were bit-identical. Overall root mean square error was **0.251832504736**. The largest absolute difference was **3.02937483788** at step 13, vocabulary ID 2100.

KL divergence runs from FP32 to the engine, in nats. Full KL uses every vocabulary entry. Q4-029’s grouped score keeps the reference top 256 and pools the remaining probability. The pinned scorer stores the log normalizer in FP32. Rounding can put grouped KL above full KL when the divergence is small, as at step 58.

| KL | Mean | Median | p99 | Maximum | Peak step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 0.00312720998107 | 0.0000658847219833 | 0.0408402094469 | 0.0460409398177 | 34 |
| Grouped | 0.00304185855229 | 0.0000622612936285 | 0.0405253871972 | 0.0460408399329 | 34 |

Each step contributes one top-1 comparison. The table rounds errors and KL to six significant digits. `positions.csv` retains full precision, worst IDs and both ranks.

| Step | Engine ID | FP32 ID | Match | RMSE | Max abs | Full KL | Grouped KL |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11751 | 11751 | 1/1 | 0.132486 | 0.770218 | 0.00542721 | 0.00496682 |
| 2 | 13 | 13 | 1/1 | 0.131079 | 0.707716 | 0.000671183 | 0.000654506 |
| 3 | 561 | 561 | 1/1 | 0.219547 | 1.12788 | 0.0202105 | 0.0193539 |
| 4 | 6511 | 6511 | 1/1 | 0.25362 | 1.28942 | 0.0150613 | 0.013257 |
| 5 | 314 | 314 | 1/1 | 0.235636 | 1.11403 | 0.000886318 | 0.000863748 |
| 6 | 9564 | 17163 | 0/1 | 0.159203 | 0.781507 | 0.0114801 | 0.0113227 |
| 7 | 369 | 369 | 1/1 | 0.264663 | 1.71179 | 0.000127922 | 0.000115465 |
| 8 | 19241 | 19241 | 1/1 | 0.275109 | 1.79174 | 0.00442196 | 0.00426626 |
| 9 | 13 | 13 | 1/1 | 0.245582 | 1.23595 | 0.000744589 | 0.000738311 |
| 10 | 561 | 561 | 1/1 | 0.236521 | 1.24409 | 0.0232983 | 0.0228901 |
| 11 | 6511 | 6511 | 1/1 | 0.426981 | 2.27676 | 0.00342507 | 0.0029189 |
| 12 | 314 | 314 | 1/1 | 0.343031 | 2.05014 | 0.000640449 | 0.000606867 |
| 13 | 14898 | 14898 | 1/1 | 0.548913 | 3.02937 | 0.0377858 | 0.0372862 |
| 14 | 369 | 369 | 1/1 | 0.3002 | 1.68215 | 6.81439e-05 | 6.04287e-05 |
| 15 | 21047 | 21047 | 1/1 | 0.298569 | 1.51251 | 0.00108408 | 0.00104457 |
| 16 | 13 | 13 | 1/1 | 0.209749 | 1.0781 | 0.00148325 | 0.00148032 |
| 17 | 561 | 561 | 1/1 | 0.288356 | 1.54067 | 0.0162651 | 0.0159865 |
| 18 | 6511 | 6511 | 1/1 | 0.343124 | 1.76969 | 0.00160499 | 0.00146842 |
| 19 | 314 | 314 | 1/1 | 0.194616 | 0.96208 | 7.28477e-05 | 6.86237e-05 |
| 20 | 17163 | 17163 | 1/1 | 0.193001 | 0.925537 | 0.00514472 | 0.00511191 |
| 21 | 369 | 369 | 1/1 | 0.207361 | 1.03588 | 2.97969e-05 | 2.86123e-05 |
| 22 | 23327 | 23327 | 1/1 | 0.241107 | 1.21737 | 9.92631e-05 | 9.68347e-05 |
| 23 | 13 | 13 | 1/1 | 0.134679 | 0.730559 | 6.76474e-05 | 6.66268e-05 |
| 24 | 561 | 561 | 1/1 | 0.20021 | 1.21125 | 0.000625098 | 0.000613059 |
| 25 | 6511 | 6511 | 1/1 | 0.536225 | 2.93623 | 0.000178699 | 0.000154527 |
| 26 | 314 | 314 | 1/1 | 0.262135 | 1.2782 | 7.38808e-06 | 6.79263e-06 |
| 27 | 32208 | 32208 | 1/1 | 0.189887 | 1.08864 | 0.000284483 | 0.000284415 |
| 28 | 369 | 369 | 1/1 | 0.128677 | 0.616034 | 4.39407e-07 | 5.37997e-07 |
| 29 | 77916 | 77916 | 1/1 | 0.182453 | 0.979988 | 5.61965e-05 | 5.58499e-05 |
| 30 | 13 | 13 | 1/1 | 0.137743 | 0.694531 | 3.68597e-05 | 3.65081e-05 |
| 31 | 561 | 561 | 1/1 | 0.153216 | 0.856585 | 0.000164186 | 0.000162399 |
| 32 | 6511 | 6511 | 1/1 | 0.20145 | 1.02489 | 1.75483e-06 | 1.49064e-06 |
| 33 | 314 | 314 | 1/1 | 0.176515 | 0.931336 | 1.01232e-06 | 9.09428e-07 |
| 34 | 279 | 279 | 1/1 | 0.260447 | 1.66917 | 0.0460409 | 0.0460408 |
| 35 | 24844 | 24844 | 1/1 | 0.192799 | 1.15888 | 2.72209e-06 | 5.97552e-06 |
| 36 | 369 | 369 | 1/1 | 0.138137 | 0.643813 | 5.31061e-07 | 5.09293e-07 |
| 37 | 36492 | 36492 | 1/1 | 0.181245 | 0.952743 | 1.29834e-07 | 8.04819e-07 |
| 38 | 13 | 13 | 1/1 | 0.473186 | 2.50647 | 0.000219391 | 0.000219186 |
| 39 | 561 | 561 | 1/1 | 0.310213 | 1.74223 | 0.000154606 | 0.000152252 |
| 40 | 6511 | 6511 | 1/1 | 0.267859 | 1.30525 | 2.85224e-06 | 2.45074e-06 |
| 41 | 314 | 314 | 1/1 | 0.201371 | 1.06239 | 9.5123e-07 | 5.81701e-07 |
| 42 | 31868 | 31868 | 1/1 | 0.249516 | 1.90081 | 0.000261449 | 0.000261668 |
| 43 | 369 | 369 | 1/1 | 0.177217 | 0.945293 | 2.62752e-07 | 8.06363e-07 |
| 44 | 35938 | 35938 | 1/1 | 0.309732 | 1.56334 | 9.45588e-07 | 1.3516e-06 |
| 45 | 13 | 13 | 1/1 | 0.177482 | 1.03954 | 1.46385e-05 | 1.47017e-05 |
| 46 | 561 | 561 | 1/1 | 0.247914 | 1.51838 | 6.4122e-05 | 6.40939e-05 |
| 47 | 6511 | 6511 | 1/1 | 0.26976 | 1.41854 | 2.33648e-06 | 1.92294e-06 |
| 48 | 314 | 314 | 1/1 | 0.170224 | 0.968696 | 6.87655e-09 | 8.81152e-07 |
| 49 | 28169 | 28169 | 1/1 | 0.183304 | 1.06803 | 0.000198706 | 0.000199773 |
| 50 | 369 | 369 | 1/1 | 0.205503 | 1.36404 | 1.37437e-06 | 1.77598e-06 |
| 51 | 13762 | 13762 | 1/1 | 0.247697 | 1.34795 | 5.63686e-06 | 6.44134e-06 |
| 52 | 13 | 13 | 1/1 | 0.378719 | 1.91176 | 5.82756e-05 | 5.87672e-05 |
| 53 | 561 | 561 | 1/1 | 0.210039 | 1.19817 | 4.02894e-05 | 3.93743e-05 |
| 54 | 6511 | 6511 | 1/1 | 0.197336 | 0.943758 | 2.78246e-07 | 3.26031e-07 |
| 55 | 314 | 314 | 1/1 | 0.176604 | 0.879993 | 3.24026e-07 | 3.81603e-07 |
| 56 | 33741 | 33741 | 1/1 | 0.161371 | 0.786533 | 9.75625e-07 | 1.21924e-06 |
| 57 | 369 | 369 | 1/1 | 0.113866 | 0.610359 | 2.48123e-08 | 8.0253e-07 |
| 58 | 44745 | 44745 | 1/1 | 0.165988 | 0.769674 | 2.38681e-07 | 1.13298e-05 |
| 59 | 13 | 13 | 1/1 | 0.191046 | 1.18639 | 8.9755e-07 | 1.11246e-06 |
| 60 | 561 | 561 | 1/1 | 0.213049 | 1.11885 | 3.81263e-05 | 3.77323e-05 |
| 61 | 6511 | 6511 | 1/1 | 0.382288 | 2.07879 | 1.19228e-06 | 8.83918e-07 |
| 62 | 314 | 314 | 1/1 | 0.16442 | 0.862658 | 4.86378e-07 | 4.26648e-07 |
| 63 | 23655 | 23655 | 1/1 | 0.213668 | 1.54907 | 0.00157185 | 0.0015793 |
| 64 | 369 | 369 | 1/1 | 0.129118 | 0.618742 | 2.84209e-07 | 1.36084e-06 |

## Evidence and limits

The bench directory is `~/src/gufo-f16-bench/qwen4/q4-032/`. The Nix dev shell built the probe, neighbours and bench-only generator with `gpu-test` and `-j 8`. `prepare.log` records six byte comparisons against pin `3a21d3c3d14bad64860834fca31e5bd2a192bcd1`, all equal. `build.log` and `restore.log` cover the temporary CMake include and its removal.

`generate.log` and `reference.log` record the inputs and dump hashes. `run/` holds `generated.csv`, `generated.txt`, `engine.bin`, `reference.bin` and `reference.npz`. `grade.py` used the pinned `f32_reference.py` for the fixture and grouped score. `grade.log` records the aggregate results.

Generation, the reference probe and CTest each held `~/src/.gufo-sr-gpu.lock`. With `GUFO_QWEN4_GGUF` set to the model above and `GUFO_QWEN4_CORRUPT_DIR` set to `~/src/gufo-f16-bench/qwen4/q4-013/corrupt`, `ctest --test-dir build/gpu-test -R qwen4exp --output-on-failure` passed **18/18** in 119.67 s with no skips (`neighbours.log`, `LastTest.log`).

This gate covers one short greedy continuation. It leaves independent FP32 generation after step 6, broader quality, long contexts, sampling modes and serving speed unproven. Q4-052 owns serving speed.
