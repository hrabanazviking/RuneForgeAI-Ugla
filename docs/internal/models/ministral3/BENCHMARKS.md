# Ministral-3-3B benchmarks

Measured 2026-11-30 on purpleraider (Strix Halo, gfx1151), this
tree (yrsa/mistral-delta). Reference column: llama.cpp build
dd6b945 on the same machine, CPU (-ngl 0), same prompt.

## HTTP serve path (gate d)

Side instance `gufo serve llm -c 8192` on a spare port (the
resident production instance was never touched), llama.cpp-style
/completion, greedy, cache_prompt off. Prompt: 2048 tokens
(2047 text tokens + BOS as each server accounts it).

| Column | pp2048 (t/s) | tg128 (t/s) |
|---|---|---|
| Gufo (GPU forward, this tree) | 103.35 | 34.20 |
| llama.cpp CPU (reference) | 986.44 | 28.43 |
| llama.cpp CPU, ids prompt (cross-check) | 1168.45 | 30.21 |

Gufo decode beats the CPU reference; Gufo prefill is ~9.5x
slower -- the prefill pocket named in BASELINE.md (serial-softmax
attention + one attention launch per token per layer). The
completion text was coherent and on-prompt.

## In-process prefill pace (gate driver, GPU forward)

| Prompt tokens | Prefill wall | Pace |
|---|---|---|
| 4096 | 55.1 s | 74 t/s |
| 8192 | 257.6 s | 32 t/s |
| 16336 | 1019.4 s | 16 t/s |

The falling pace is the O(pos) serial softmax inside every
attention call: prefill cost grows quadratically in depth with a
large constant. Correctness at these depths is graded in
QUALITY.md (all legs exact); speed at depth is the named pocket,
not a silent one.
