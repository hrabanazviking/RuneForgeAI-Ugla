# Per-model speed baseline — dense Qwen3 IQ1 rungs (Zen-4B)

Standing-program baseline for the T1 second tranche, in the speed
campaign's per-model shape. Machine: purpleraider (ROG Flow Z13,
gfx1151, ROCm/HIP). Method: warm in-process `gufo bench
-p 2048 -n 128` at depth 0, f16 KV (the bench's default cache),
side-instance HTTP beside it; llama.cpp CPU column is the banked
T1b reference (different conditions, stated not hidden).

## Numbers of record (clean window)

| Rung | pp2048 (tok/s) | tg128 (tok/s) | HTTP pp (1755-tok TTFT) | HTTP tg (streamed) |
| --- | ---: | ---: | ---: | ---: |
| IQ1_S | 523.10 ± 10.43 (-r 3) | 54.24 ± 0.14 (-r 3) | ~341 | 4.11 |
| IQ1_M | 518.89 (-r 1) | 50.37 (-r 1) | ~455 | 11.27 |

Reference column (llama.cpp CPU, ~3300 depth, banked T1b):
pp 403.8 tok/s, tg128 27.2 tok/s.

## Variance and contention (filed, not hidden)

The resident Gufo was in bursty production use during this gate;
several passes are contention walls and are NOT baselines:
IQ1_S cold single-rep 407.69 / 27.48; IQ1_M -r 3 under contention
250.23 ± 121.82 / 15.00 ± 9.07 (and 226.40 / 15.36, 222.50 /
37.75 on neighbouring passes). The clean-window rows above are
the baseline; any future speed slice re-measures in a quiet
window before claiming a delta.

## d8192 spot — measured non-completion (a finding)

`gufo bench -d 8192 -p 2048 -n 128` did not complete a single
repetition for either rung: >10 GPU-minutes per attempt, alone
and (later) with two spots sharing the GPU. Structural cause, by
construction of the admitted path: prefill for these types runs
the BF16-dequant fallback, which dequantizes the full weight set
to BF16 for every prefill chunk (`prefill_chunk.cpp` →
`LaunchDequantizeToBf16`); at 8192 depth + 2048 prompt the chunk
count multiplies that full-weight dequant until the spot is
impractical. This is a prefill-side cost of the fallback road,
not a decode cost and not a correctness issue (the same path
produced the graded generations and the d0 numbers above).
Named speed-campaign target: cache the BF16 weight expansion
across chunks of one prefill (or admit a native prefill GEMM for
the Sub16 formats) — the before/after measure is this spot.

## Physics line

Decode at d0 is DRAM-bound weight streaming: IQ1_S moves
0.98 GiB of weights per token at tg128 54.24 tok/s ≈ 53 GiB/s of
effective weight traffic on the shared-memory APU (plus KV and
activation traffic) — the rung sits in the same ~50 tok/s band as
the first tranche's IQ2_XS/IQ2_S/IQ3_XXS (52.77 / 50.52 / 49.89)
despite moving ~25% fewer bytes per token than IQ2_XS
(1.30 GiB), i.e. decode is not purely byte-bound at these sizes;
launch overhead and the attention scan share the wall.

## Named scalar pockets (for the speed campaign)

1. **QuantWarpSub16Dot decoder (the dense hot path)** — every
   GEMV row-dot (fused QKV, attn_output, FFN gate/up/down, LM
   head) decodes 16-element sub-blocks per lane. The IQ1 cases
   add per-group grid-table loads (2048-entry IQ1 grid, uint32
   packing, nibble extraction per element) — the nibble unpack
   is per-element scalar work inside the inner loop and is the
   first place to profile on this rung.
2. **Prefill BF16-dequant fallback** — one thread per element
   through `QuantBlockElement` (a full sub16 decode per element,
   no reuse of the scale/delta work across the 16 elements of a
   sub-block), repeated per chunk (see the d8192 finding).
3. **Dense decode attention** — single-warp-per-head online
   softmax, serial scan, no split-K at head_dim 128 (dense
   slice's handoff, unchanged by this tranche).
4. **Streamed-HTTP tg gap** — ~11 tok/s (and 4.11 on the worst
   pass) vs ~50 in-process on identical artifacts; serving-stack
   overhead, already a named speed target from the dense gate.
