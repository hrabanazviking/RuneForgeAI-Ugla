# Streaming behaviour at F16 (F16-169)

Phase 10 re-proof of the item-3 result on the integrated F16
tree: streamed == non-streamed, at depth, speculation off and
on. Full record: F16-169_RECORD.md in the campaign folder
(~/workspace/your_files/gufo-f16-speed-robustness/); evidence
on purpleraider in ~/src/gufo-f16-bench/stream169/.

## Gate

Streamed (SSE) and non-streamed generation must be
byte-identical at depths 0/2048/8192, speculation on and off.
Fidelity: byte-identical is the gate.

## Method

Side serve instance (port 18773, context 16384,
--cache-ram-bytes off, --think off, -t 0 -s 42) on the real
E4B F16 rung (sha256 b1945ca2...), /v1/completions, greedy
temperature 0, seed 42, max_tokens 32 pinned identically on
both paths. Depths are admitted prompt-token counts verified
in response usage: 13 (depth 0), 2056 and 8202 (whole-sentence
filler + fixed suffix, calibrated on completion-usage counts;
nearest reachable at-or-above the 2048/8192 targets).
Streamed bytes are the reassembled SSE choices[0].text
deltas; comparison is exact UTF-8 byte equality + sha256.
Speculation on = --speculative mtp with the E4B MTP sidecar
(sha256 b6a72311...); engagement proven by usage
draft_tokens/draft_tokens_accepted, ACCEPTANCE log lines and
the --draft-trace file (MTP leg only: on this tree
--draft-trace refuses to load without an MTP drafter).

## Result: GATE MET, identical everywhere

| Spec | Depth (prompt tok) | sha256 (both paths) | Bytes | Finish |
|---|---|---|---|---|
| off | 0 (13) | d26aef6c6304149a... | 160 | length |
| off | 2048 (2056) | a70f2e7f5db40554... | 40 | stop |
| off | 8192 (8202) | a70f2e7f5db40554... | 40 | stop |
| mtp | 0 (13) | d26aef6c6304149a... | 160 | length |
| mtp | 2048 (2056) | a70f2e7f5db40554... | 40 | stop |
| mtp | 8192 (8202) | a70f2e7f5db40554... | 40 | stop |

The sha256 also matches across speculation modes at each
depth. MTP draft acceptance on the measured requests:
26/26, 22/7, 21/6 (proposed/accepted). No divergence found;
no defect slice arises.

## Battery

Neighbours (http_server, http_serve_hardening, openai_chat,
metrics_golden, http_server_signals): 5/5 Passed.
ctest -L gemma4: 59 passed / 2 skipped / 3 failed of 64 —
the failures are exactly the F16-159 allowed three
(gemma4.artifact, gemma4.target, gemma4.kv_q8_recheck /
F16-139-D1). Measurement-only slice: no engine code changed.
Base: fork/main a57dd3c0; binary sha256 419324ac....
