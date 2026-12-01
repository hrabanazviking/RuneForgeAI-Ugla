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
