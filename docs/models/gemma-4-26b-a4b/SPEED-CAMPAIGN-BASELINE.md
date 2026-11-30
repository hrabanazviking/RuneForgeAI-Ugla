# GUFO SPEED CAMPAIGN — PHASE 0 BASELINE

Measured 2026-11-30 on purpleraider (ROG Flow Z13, Radeon 8060S gfx1151,
128 GB unified LPDDR5X), resident workload: Gemma-4-26B-A4B-it-heretic
**Q8_0** (26,859,855,008 B; 30 layers, hidden 2816, 128 experts top-8,
~4.3B active params, ctx 262144, 658 tensors, **no MTP/nextn tensors**).
Binary: the installed nix build the resident serves (gufo-resident's
30-vision drop-in build), native `gufo bench` (gemma4 bench driver,
greedy). Raw logs: `~/gufo-speed-bench/` on purpleraider.

## Methodology law (learned this session, binding on all later slices)
- **Warm the GPU first.** A cold session's first prefill measures ~half
  speed (pp2048: 1508 ± 400 cold vs 2987 ± 9 warm). Every bench chain
  starts with a discarded warm-up run. The 2026-11-29 HTTP numbers were
  taken mid-warm and stand as the comparator for the serving path.
- Same machine, same model file, same bench driver, greedy, per config.
- Fidelity gate per slice: teacher-forcing rank + logit gap vs the
  pre-change build (Aesir comparator discipline); `--validate-prefill`
  exists in `gufo bench` for prefill logits.

## Reproduced baseline (warm, native)
| Test | Result | Comparator (2026-11-29 HTTP) |
| --- | ---: | --- |
| pp2048 @ d0 | **2987 ± 9 tok/s** | — |
| tg128 @ d0 | **42.4 ± 0.1 tok/s** | decode 40.4–41.1 warm |
| tg128 @ d8192 | **40.25 ± 0.02 tok/s** | — |
| tg128 @ d32768 | **37.72 ± 0.06 tok/s** | long-ctx decode 37.9 |
| pp256 @ d32768 | 1215 ± 1 tok/s | — |
| Model load | ~4.2 s | — |

Native tg runs slightly ahead of the HTTP path (42.4 vs 40.4–41.1):
~4% is serving/supervisor overhead and sampling settings, not engine.

## Build geography (discovered in Phase 0 — governs all slices)
- The resident binary is **upstream gufo core 4938016** (Extension API
  0.2.14) + the gemma4 extension @ 4638154, built "dirty" with the
  vision campaign's body-cap/drain fixes. Its bench numbers are
  identical to the nix-profile build's on all four tests (pp 2998 vs
  2987, tg 42.45 vs 42.38, tg@d8192 40.39 vs 40.25) — one baseline
  serves both.
- The house fork line (yrsa/our-gufo @ 1c95dae3, and gufo-dev @
  e4a8857b) computes Extension API **0.3.56** and **cannot link the
  extension** (configure-time gate). The extension's port to API 0.3.x
  is a separate, uncommissioned follow-on. Gemma4 speed work therefore
  builds as: core worktree `~/src/gufo-speed-core` @ 4938016 (the
  extension flake's own pinned core) + extension repo — the resident's
  exact build recipe.
- Baseline reproduction used the installed binaries; slice iteration
  uses the campaign's own build of that recipe. **Fresh-build check
  (2026-11-30 ~06:31 EST): the campaign build (core 4938016 +
  extension 4638154, gpu-test preset) benches pp2048 3009.72 ± 23.42,
  tg128 42.46 ± 0.23 — identical to the installed builds. No source
  drift; the harness is faithful.** Its only build failures are the
  three known pre-existing GPU-test targets (qwen_image_21 kernel +
  weight-upload, inference_backend_gpu_test).

## Kernel-level profile (source-verified, both repos read in full)
- One decode token = **~400 small kernel launches** on one stream
  (~13–14 per layer × 30) + an expert side stream with a fork/join
  event pair per MoE layer, **no HIP graph capture anywhere**, and a
  **hard stream sync at every token's readback** (ReadArgmax/
  ReadCandidates). The pipeline fully drains per token.
- MoE routed GEMV dequantizes Q8_0 **on the fly, scalar FP32**
  (32 values/lane-task, `alignbyte` realignment of the 34-byte
  blocks); at rows=1 every selected expert's matrices stream from
  DRAM once per token — bandwidth-bound by construction. At verify
  widths (rows ≤16) up to 4 slots share one weight decode.
- Decode attention is split-K row-split kernels (2 launches/layer);
  the WMMA dequant-tile attention is prefill-only.
- q8_0 KV read path: **scalar per-lane dequant + an fp32→fp16
  round-trip per value**, no LDS staging on hd256 sliding layers,
  scalar staging on hd512 — the mechanism behind the measured −17%.
- `--prefill-weights` decoded/compact are **inert for Q8_0 at the
  26B's widths by design** (decoded: never for Q8_0; compact: K-quants
  only) — the measured no-gain is structural, not a bug.
- Prompt lookup gating: `BeginCycle` builds a draft cycle **only if
  `HasMtp()`** (`engine.cpp:1345`); the verify path (one Forward over
  all rows + FinishCycle chain walk) is already fully generic over
  proposal sources. A lookup-only mode is a small, well-fenced change.

## Lever probes (measured, warm, same harness)
| Lever | Result | Verdict |
| --- | --- | --- |
| `--prefill-weights decoded` | pp2048 2967 ± 42 | **No gain** vs off (2987 ± 9) |
| `--prefill-weights compact` | pp2048 2951 ± 39 | **No gain** vs off |
| KV cache `q8_0` @ d8192 | tg 33.38 ± 0.17 vs f16 40.25 | **−17%: REGRESSION.** Half the KV bytes, slower decode — dequant-on-read costs more than the bandwidth saved at these depths. Mechanism: see indictment #3. |
| Speculation in AR mode | cycles=127/128 tok, drafted=0, lookup_proposed=0 | **No speculation of any kind runs without a draft model.** Prompt lookup exists (prompt_lookup.hpp, engine CycleDraft) but only proposes inside MTP cycles. |
| MTP | — | **Cannot engage:** the heretic GGUF has no nextn tensors and no `gemma4-assistant` GGUF exists on the machine; downloads are barred by campaign rails. Card reference (Q4, feat/gemma engine): MTP mixed tg 78.8 vs AR 53.5 — the largest known lever, parked on the Jarl's word. |

## The physics (why the indictment is shaped this way)
Decode at 42.4 tok/s moves ≈5.5–6 GB of weights+KV per token ≈
**~240 GB/s effective — at the LPDDR5X ceiling (~256 GB/s theoretical)**
of the Z13's unified memory. Autoregressive decode is
**bandwidth-saturated**: kernel tuning of the AR step can only win
single-digit percent. Prefill (2987 tok/s) is compute-side and has real
headroom. Anything "vast" must either verify several tokens per
weight-read (speculation) or move fewer bytes per token.

## Ranked indictment (each later slice names its number)
1. **No speculation on the resident path.** Build a **lookup-only
   speculative mode** for the gemma4 engine: let BeginCycle construct
   lookup draft cycles without an MTP head, verified through the
   existing generic verify path (source study: a small, well-fenced
   change — copies already flow through FinishDraft/FinishCycle as
   point-mass proposals). No download needed. Payoff is
   workload-shaped: agent/code/repetitive text (the house's actual
   serving load) accepts long lookup runs; free prose accepts few.
   This is the only in-rails lever with >1.3× potential on decode.
2. **Launch serialization + per-token drain.** ~400 launches/token
   and a full pipeline drain at every readback. HIP graph capture of
   the decode step (the fork's Qwen path proves the pattern; the
   extension must capture its own step, per-session/per-KV-generation)
   plus, if separable, removing the drain. Estimated 5–10% on AR tg —
   worth one slice, honest verdict either way; it also multiplies
   the value of slice 1 (cheaper verify cycles).
3. **KV q8_0 read path.** Mechanism found: scalar per-lane dequant +
   fp32→fp16 round-trip, no LDS staging at hd256. A vectorized/
   staged q8 KV read could flip q8_0 positive at depth, where KV
   traffic share grows (tg falls 42.4 → 37.7 from d0 → d32768 on
   f16). Medium value, depth-only.
4. **Prefill gap vs the extension card — CLOSED as stated.** Card:
   pp2048 ≈ 3781 was Q8_XL on the retired feat/gemma engine; the
   resident recipe (core 4938016 + extension) measures 2987–2998
   warm, and both prefill-weights modes are inert for Q8_0 by
   design. No slice; the number to beat is 2990, and prefill is not
   where the resident workload hurts (decode is 30–100× more of the
   agent-chain wall time).
5. **Cold-clock prefill penalty (~2×).** Not engine code: GPU clock
   state after idle. The resident loads on demand into a cold GPU, so
   the Jarl's tools meet the slow number first. Recorded for Yrsa;
   any mitigation is resident/machine policy, outside campaign rails.

## Explicit non-goals / parked
- MTP: parked on the missing assistant GGUF (Jarl's word required).
- Local requant of the heretic (Q8_0 → Q4_K_M) would roughly halve
  bytes/token, but fidelity is *not* unchanged by construction — it is
  a quality/speed trade to present with its measured fidelity delta,
  never a slice that claims this campaign's gate.
- Batched-serving throughput: real for multi-agent load, invisible to
  the single-stream agent-chain comparator. Noted, not indicted.

## Per-model structure (standing program)
This file is the first per-model baseline. Each newly admitted model
type (dense Qwen3 next, per the transplants line) gets its own
`BASELINE-<model>.md` from the same harness: warm methodology, pp/tg at
d0/d8192/d32768, lever probes, physics line, ranked indictment.
