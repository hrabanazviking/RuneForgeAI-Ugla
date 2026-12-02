# Streamed-HTTP tg gap (sr3) — reproduction and localization

Item 3 of the Gufo speed + robustness campaign. Base: integrated head
09e0c5f8. Artifact: zen-4b.i1-IQ1_S.gguf (Zen 4B, IQ1_S), HIP dense
Qwen3 path, gfx1151. All runs flock-guarded on the shared GPU lock,
side instances only (port 18531); the resident was never touched.

## The historical figure does not reproduce

The T1 IQ1 gate recorded bench tg128 54.24 t/s vs HTTP streamed tg
4.11 t/s. On the integrated tree (pristine 09e0c5f8 build), warm,
greedy, gate prompt class (SEED x45, ~1755 prompt tokens, tg128):

| Path | tg (t/s) | ms/token |
| --- | ---: | ---: |
| gufo bench (direct executor) pp2048/tg128 | 34.90 (repeat 26.46) | 28.7 |
| HTTP streamed (gate method: chunks / (last - ttft)) | 15.52 | 64.4 |
| HTTP non-streamed (server timings predicted_per_second) | 15.68 | 63.8 |

Streamed output was byte-identical to non-streamed. Inter-chunk gaps
were uniform (p50 66.1 ms, p95 70.9 ms), not bursty.

## Localization: streaming transport is exonerated

Streamed and non-streamed decode run at the same rate, and the
server's own decode accounting (decode_tps in the request log,
predicted_ms in timings) matches the client-side streamed rate.
The SSE writer, the Request::Wait condition-variable delivery and
PublishPiece are all immediate-notify; there is no poll or sleep in
the token path. The gap is inside serve decode itself, versus the
direct-executor bench path (gufo bench for Qwen drives a raw
QwenGpuExecutor via RunQwenBenchmark; serve drives the same executor
through the scheduler + component-cache continuation adapter).

## The serve penalty is linear in context depth

Streamed tg by prompt depth (same serve, warm):

| Prompt | Depth (tokens) | tg (t/s) | ms/token |
| --- | ---: | ---: | ---: |
| short (depth ~5-37, from request log decode_tps) | ~37 | 67.4 | 14.8 |
| SEED x5 | ~195 | 46.9 | 21.3 |
| SEED x15 | ~585 | 31.5 | 31.7 |
| SEED x45 | ~1755 | 15.3-15.5 | ~65 |

Fit: per-token cost ~ 15.9 ms + depth x ~28 us. The slope equals
copying the full FP16 KV footprint (~148 KB per context token, the
measured snapshot size per token) at ~5 GB/s per generated token --
a host-path copy rate, not device bandwidth. Candidates not yet
bisected (GPU time was consumed by a sibling campaign soak holding
the shared lock): per-token state/frontier publication in the
continuation path, or a paged-KV attention fallback in the adapter's
executor configuration. The cache-off serve (--cache-ram-bytes off)
bisection and a gdb stack sample during deep decode are scripted
and queued on the test host (/tmp/sr3/runexp2.sh, /tmp/sr3/runexp3.sh).

## What the historical 4.11 t/s most likely was

243 ms/token matches none of today's paths. The gate-era binary
predates the sr4 IQ1 lane-unpack and sr1/sr2 integrations, and the
gate ran its side instance while sibling campaign work shared the
GPU. Most likely: the pre-integration IQ1 decode path (scalar lane
unpack, since fixed by sr4) compounded by contention -- an artifact
of its day, not a streaming defect. The residual real gap on the
integrated tree is ~2.2x at depth ~1755 (bench 34.9 vs serve 15.5),
growing with depth, and it is a serve-decode problem, not an HTTP
streaming problem.

## Resolution (sr3 follow-up, 2026-12-01)

### EXP-A: serve context bisection — hypothesis refuted

Serve with `-c 4096` (matching the bench arena) at depth ~1755 gave
tg 14.05 t/s, the same as serve at the default context (15.3-15.5).
The max_context / arena-layout hypothesis does not survive: context
size is not the copying or slowing agent.

### EXP-B: rocprofv3 kernel timings — the penalty is the decode kernel

Kernel traces (rocprofv3, SDK 10.1) of bench and serve at matched
depths name one kernel: `QwenDecodeOnlineAttentionHalfPtrKernel<128>`,
launched 36x per generated token (once per layer) on every path.
Per-launch duration is linear in depth at ~0.95 us per position:

| Run | Depth | Attn kernel median/launch |
| --- | ---: | ---: |
| bench tg (depth 0) | ~160 | 37 us |
| serve SEED x5 | ~195 | 199 us |
| serve SEED x45 | ~1755 | 1876 us |
| bench tg @ d2048 | ~2048 | 2180 us |

The bench depth sweep tells the same story as serve (gufo bench
tg128: 41.0 @ d0, 28.2 @ d512, 19.2 @ d1024, 11.4 @ d2048). The
original "bench 34.9 vs serve 15.5" contrast was a measurement
artifact: bench tg rows at depth 0 call Reset() and generate from a
16-token prompt, so the historical bench figure never measured deep
decode. There is no serve-specific penalty: serve simply always
runs at real depth. The earlier candidates stay ruled out (cache-off
null result; the server's own copy accounting ~0; EXP-A above).

Root cause: the decode attention kernel runs one wavefront per Q
head and walks the KV cache in a serial position loop with only a
2-position load window. The online-softmax recurrence is sequential,
so with almost no loads in flight the loop is bound by exposed
memory latency (~0.95 us/position), not bandwidth: at depth 1755 the
kernel alone costs ~51 ms of the ~65 ms per generated token.

### Fix

`src/families/qwen/kernels/attention_decode_graph.hip`
(`QwenDecodeOnlineAttentionHalfPtrKernel`): widen the load window
for head_dim <= 128 from 2 to 8 positions. All K/V loads for the
window are issued before any reduction; the per-position score,
softmax and accumulation arithmetic and its order are unchanged, so
results are bit-identical. HeadDim 256 keeps the 2-position window
(its per-position register footprint is twice as wide; a 16-position
window at head_dim 128 was also tried and measured worse — register
spilling: tg @ d2048 fell back to 10.0 t/s).

### Proof (same harness, before = pristine binary, after = fixed)

Serve, SEED prompts, greedy, tg128:

| Depth | Before (t/s) | After (t/s) |
| --- | ---: | ---: |
| ~195 (x5) | 43.7-46.9 | 58.3 |
| ~585 (x15) | 31.5 | 47.3 |
| ~1755 (x45) | 12.6-15.5 | 30.3 |

Bench tg128 by depth: d0 41.0 -> 68.5; d512 28.2 -> 51.0;
d1024 19.2 -> 38.6; d2048 11.4 -> 27.4. The depth slope falls from
~31 us to ~11 us per depth-token.

Fidelity: greedy generation at depth ~1755 is byte-identical
before/after (sha256 6bf390765c102800... on both binaries), and
streamed == non-streamed remains byte-identical after the fix.

ctest (gpu-test profile, full build): 364/376 passed. The 12
failures are exactly the documented allowed/pre-existing set for
this tree (http_server_test, qwen_chat_template_test,
check_extension_isolation_test, extension_target_ownership_gate,
kernel_resources_test, persistent_deltanet_test, qwen_ssm_ops_test,
the two unbuildable stale targets qwen_image_21_weight_upload_test
and qwen27b inference_backend_gpu_test, and the three
fixture-absent qwen38_flash_next tests) — no growth.
