# Ministral-3-3B baseline

Warm baseline, 2026-11-30, purpleraider, this tree
(yrsa/mistral-delta). All numbers measured this session; sources
named per row.

## Serve baseline (d0)

- HTTP pp2048: 103.35 t/s; tg128: 34.20 t/s (Gufo serve,
  -c 8192, GPU forward; BENCHMARKS.md). Reference on the same
  machine (llama.cpp CPU): 986.44 / 28.43 t/s.
- Short-prompt GPU prefill (gate driver, incl. process start):
  0.77-0.93 s for ~30 tokens.

## Length-leg depths (graded, QUALITY.md)

- Exact (rank-0 48/48, gap 0.0, free-run identical) at 4096,
  8192, and 16336+48 -> position 16383, the YaRN boundary.
- GPU prefill wall: 55.1 s @ 4096, 257.6 s @ 8192, 1019.4 s @
  16336.

## Pockets (named, with the road for each)

1. **Prefill speed at depth** -- the attention kernel's softmax
   is a single-thread serial pass over the score row (the M1
   race fix kept the serial shape deliberately: correctness
   first, no extra shared memory). Prefill pace falls 74 -> 32
   -> 16 t/s across 4096 -> 16336. Road: parallel online-softmax
   (two-pass tree reduction or flash-style tiling), which also
   lifts pocket 2.
2. **GPU context cap 16384** -- score row in dynamic shared
   memory hits the 64 KiB LDS workgroup limit at exactly 16384
   positions; ctx 16448 launches fail (HSA invalid allocation,
   measured). The file's native context is 262144 and its
   attention-temperature region starts past 16384: both wait on
   the same online-softmax kernel road as pocket 1.
3. **Serve default context** -- `gufo serve llm` without -c
   sizes the GPU KV cache for the native 262144 context
   (55.9 GB), allocation fails, and the runner silently falls
   back to the CPU forward (measured in this session's first
   serve attempt; with -c 8192 the GPU forward engages). Road:
   clamp the default serve context to what the admitted GPU
   path holds, and log the clamp.
4. **CPU forward speed** -- ~3-4 s/token (per-token full
   dequant in the decode route); a 16384-token CPU prefill is
   ~15 h, which is why the length leg is GPU-graded with a CPU
   frontier cross-check at 192. Road: batched CPU prefill GEMM
   (family-level, shared with SmolLM2).
