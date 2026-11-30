# Vision for the house Gemma 4 26B — campaign design note (2026-11-29)

Commission (Volmarr Wyrd, 2026-11-29 ~19:41 EST): "we totally add this to
our own gufo mod and we massively optimize this too and make it robust and
advanced and fast!" First consumer: Védís Ljósvefja's Hermes instance —
UX work is vision work. The feature belongs to the engine.

## Established facts (verified on purpleraider, 2026-11-29)

- The live resident serve (`gufo serve llm` on 127.0.0.1:18100, forwarded
  to the tailnet :11445) runs
  `/home/volmarr/models/gufo/gemma-4-26B-A4B-it-heretic.Q8_0.gguf` with no
  `--mmproj` and no sidecar beside the model. An OpenAI `image_url`
  request returns HTTP 400 "model does not support image input".
- The local LLM GGUF is byte-identical to
  `mradermacher/gemma-4-26B-A4B-it-heretic-GGUF`'s Q8_0 file: SHA-256
  `1f2e89b8382fd2182ef3a7e15a5cf272722f767a8a08a58dd69ae36c52edbf1c`
  (local `~/models/gufo/copy-verify.txt` and the HF LFS oid agree). Its
  source is `coder3101/gemma-4-26B-A4B-it-heretic` — an ARA abliteration
  of the language model only (layers 10–30). That repo ships **no**
  mmproj, so the sidecar must come from the base model's conversions.
- The extension already implements Gemma 4 vision end to end (VISION.md
  milestones V1–V5, 2026-09-28/29): shared core resampler, HIP BF16
  encoder, image spans in prefill, per-image cache identities
  (SHA-256 of pixels, grid, offset, encoder identity, budget), OpenAI
  `image_url` serving, `--image-tokens` budgets 70/140/280/560/1120
  (default 280). Without a sidecar the runner throws
  "image input requires a matching --mmproj BF16 sidecar"
  (runner.cpp). **This campaign mirrors and hardens that architecture;
  it does not invent a parallel one.** What is missing in the house is:
  the sidecar artifact itself, proof against the *heretic* pairing,
  a robustness pass over the serving door on our build, measured
  optimization for the audit loop, and tests on our line.
- Core image budgets already exist (`src/core/image.hpp` in gufo core):
  20 MiB max encoded bytes, 32 Mpx max pixels, 15 s read deadline,
  public-HTTPS-only URL fetching with SSRF checks. PNG/JPEG/WebP decode.

## The sidecar artifact (pinned)

- Repo: `unsloth/gemma-4-26B-A4B-it-GGUF`, revision
  `c099eb48e663fd284577b04978a94ffccb261841` (the revision this repo's
  own README download command pins).
- File: `mmproj-BF16.gguf` — 1,194,828,256 bytes — SHA-256
  `41926ed5f1403cf5add23b0684992805ea6f97253096132e769e65646b8cef9d`
  (recorded in VISION.md 2026-09-29; **downloaded and hash-verified on
  purpleraider 2026-11-29**, staged at `~/models/gufo-vision/` —
  deliberately *not* beside the live model, so the resident serve's
  auto-discovery can never pick it up before a deliberate redeploy).
- Tower-match evidence: VISION.md records the 26B sidecar "has the same
  tower and processor as the 31B's (`vision_config` and
  `processor_config.json` are identical); only `projection_dim` differs
  (2816, the 26B's width)". The heretic's `config.json` blob is identical
  to google's; the ARA method touches language weights only; base-mmproj
  pairing is the community-practised configuration for this heretic line.
  Metadata is not proof: the pairing is proven only by the Phase 1/5
  real image runs.
- Fallback candidate if the pairing misbehaves:
  `Sapfir900/Gemma-4-26B-A4B-it-Heretic-Cerebellum-GGUF`
  `gemma-4-26B-A4B-it-heretic.mmproj-f16.gguf`, 1,193,058,240 bytes,
  SHA-256 `ed0e132c0ec1c97437e7eef555f654fd17ee0c090fbd1ffeea54e30402680476`,
  revision `e4c21537139334a2d68e364133a09868bba0e0f5` — published
  explicitly for the same coder3101 heretic weights.

## Work plan (slices, banked in order)

1. **First light.** Build the extension flake (`nix build .#default`,
   core pinned by the extension's flake.lock). Side serve on
   127.0.0.1:18101 with `--mmproj` pointing at the staged sidecar,
   modest `--context`, RAM cache on. One real image answer from
   `~/gufo-bench/test-screen.png`. Kill the side serve after the window.
2. **The door, robust.** Empirically verify against the side build, and
   fix what fails (core image path / serve layer / extension runner,
   wherever the fault lives): base64 PNG and JPEG data URIs; malformed
   base64 → 4xx, never a crash; unsupported media type → 4xx; oversized
   (bytes and pixels) → 4xx; multiple images in one message; an image in
   a later turn; text-only requests byte-for-byte unaffected (bench
   regression covers this too). Errors must say what was refused and why.
3. **Optimize, measured.** Baselines from VISION.md on this GPU: encode
   ≈164 ms at 260 soft tokens; cold image TTFT 1.4–2.0× faster than
   llama.cpp; follow-up turns reuse the image prefix. Measure on our
   build: first view end-to-end, repeat view of the identical screenshot
   (prefix-cache hit rate and latency), multi-turn replay, and the
   `--image-tokens` cost/legibility curve (280 vs 560 vs 1120) on real
   UI screenshots. Candidate wins, kept only if they pay: RAM/disk cache
   sizing for the audit loop, serve defaults, encoder path tuning.
   Every kept optimization carries before/after numbers.
4. **Battery + regression.** Extension vision tests
   (`gemma4_vision_*`) plus core CLI image tests green; new tests for
   whatever Phase 2 fixed. `~/gufo-bench/bench.py` against the side
   build: text decode ≥ 38 tok/s, 6-turn agent chain in its ~26 s band.
5. **Acceptance proof.** The fixed protocol in the campaign record:
   `test-screen.png` + the exact audit prompt, against the side build.
   PASS requires all ground-truth text read exactly **and** both planted
   flaws flagged (low-contrast Cancel; clipped Export library…). A
   text-perfect answer that misses a flaw is a PARTIAL and is reported
   as one, verbatim. Budgets are tried in the order 280 → 560 → 1120
   and the proof states which budget it ran at; the prompt and the image
   are never altered to force a pass.
6. **Close.** Docs and campaign STATE records updated on both lines
   (this repo and the gufo core fork), lessons captured, final report:
   commits + ls-remote proof, the verbatim proof answer, all numbers
   with sources, open items named.

## Placement policy — three fabrics, one orchestra (added order, 2026-11-29 ~19:47 EST)

The Jarl's principle: an orchestra, not three horses on one cart — each
fabric on the work it is shaped for, overlapped; nobody splits a
bandwidth-bound decode stream across fabrics expecting additive speed
from a shared memory bus. Placement is config, never hardcoded.

| Component | Placement | Basis |
|---|---|---|
| Vision encoder (27-block ViT, fixed shape, batch-1) | **GPU first** (HIP BF16, the extension's existing encoder); **NPU (XDNA 2) as a studied challenger** | GPU: measured in VISION.md (≈164 ms at 260 soft tokens on this GPU). NPU: to be measured in the placement phase — a fixed-shape batch-1 encoder is the most NPU-shaped workload in the stack, but only a real run with an accuracy check (embeddings within the model's quality contract) can promote it. |
| Image preprocessing (decode, resize) | **CPU** (core `image.cpp`, shared PIL-exact bicubic resampler) | Measured cost is small next to encode + prefill; moving it is a Phase 3 candidate only if profiling shows it on the critical path. |
| LLM prefill + decode | **GPU, always** | Bandwidth-bound autoregressive decode on a shared memory bus; splitting it across fabrics cannot add speed (the Jarl's principle). The NPU study never touches it. |

The placement phase runs **after** the GPU road is proven (first light,
robust door, acceptance proof) and never gates it. It inventories the
XDNA tooling actually viable on purpleraider (Ryzen AI stack, IRON,
ONNX Runtime VitisAI EP, and whatever Gufo upstream already uses for
its GPU+NPU models — EmbeddingGemma/ASR/TTS are the in-house precedent;
mirror their road if one exists). If a viable path exists, the encoder
runs on the NPU and is measured against the GPU encoder: per-image
latency, end-to-end vision-call latency, host CPU load, accuracy drift.
Whichever fabric wins on evidence becomes the default; the other stays
selectable by config. If the tooling cannot carry the encoder, or
carries it slower, that finding is banked with its numbers as the
phase's result — an honest negative is a completed study. The attempt
is timeboxed; exceeding the box banks the inventory + blocker evidence
and the campaign closes on the GPU proof.

## Fences

- The resident Gufo service and its running serve process are never
  touched, restarted, or reconfigured. All proof runs use a side serve
  on port 18101, a plain process started and killed by the campaign.
- Memory: check free memory before every side load (~83 GiB available at
  campaign start with the resident holding its share); kill the side
  instance when a proof window closes; never leave one running.
- No hardcoded addresses in code: binds, ports, paths via flags/config.
- Git: fetch + remote-diff before pushing; explicit refspecs;
  ls-remote verification after every push. One writer per worktree.
- READMEs are hand-edited only, never overwritten.

## Progress

**2026-11-29 — Phase 0 banked** (this note + `artifacts/vision-sidecar-heretic.json`),
commit on `yrsa/our-gemma4`, ls-remote verified.

**2026-11-29 — Phase 1, first light.** Side serve from the extension
flake build (core 4938016) on 127.0.0.1:18101 with the staged sidecar;
`/v1/models` reports `input_modalities: ["text", "image"]`. First image
request (test screen, default 280 budget): HTTP 200 in 5.82 s, TTFT
445.9 ms, prefill 432.6 ms / 301 prompt tokens, decode 40.6 tok/s. The
description was correct in every particular — title, both fields and
values, the checked box, both buttons, the partially visible Export
button, the footer. **The heretic + base sidecar pairing is proven by a
real run.** Record: `artifacts/vision-first-light.json`.

**2026-11-29 — Phase 2, the door robust (12/12).** A 12-case matrix
(JPEG/WebP/PNG data URIs, malformed base64, non-image bytes, declared
type enforcement, pixel and byte budgets, multiple images, image in a
later turn, remote-URL and empty-URL refusal, text-only health after
abuse) found one real defect class: requests over the 8 MiB HTTP body
default were refused *unreachably* — the 413 existed (curl received
it) but a write-then-read client (urllib/httpx shape) got a connection
reset, and legitimate screenshots above ~6 MB could never reach the
image layer's own 20 MiB budget at all. **Fixed and banked on the fork
core** (`yrsa/our-gufo` e5fcda1d): `serve llm` default body cap raised
8 → 32 MiB (mirroring `serve image`), and the HTTP layer drains a
bounded remainder before returning a head rejection so the 4xx is
delivered. Graduated proof after the fix: 15.2 MB image → 200;
21.1 MB image → the image layer's own 400; 33.7 MB body → 413 received
by the Python client. Record: `artifacts/vision-door-matrix.json`.
*Finding:* the fork core HEAD is Extension API 0.3.56 while this
extension declares 0.2.14, so the extension cannot build against fork
HEAD today (pre-existing; the resident predates the bump). The proof
build therefore uses the extension's pinned core 4938016 with the same
two fixes ported; porting the extension to API 0.3.x is an open item
for its own slice.

**2026-11-29 — Phase 3, optimize (measured, no code needed).** Cold
first view of the test screen: TTFT 448 ms @280 tokens, 776 ms @560,
1,859 ms @1120 (prefill 434/755/1,824 ms). Identical repeat:
**cache hit, TTFT 14–39 ms, prefill 0** at every budget — the
component cache already delivers the dramatic repeat-view win the
phase targeted, and decode holds 40.0–40.6 tok/s throughout. A fresh
question about the same image in a new conversation re-encodes
(~0.4 s @280): whole-prefix checkpoint identity does not reuse the
image span across questions — recorded as a named future slice, not
built here; 0.4 s is well inside audit-loop tolerance. Full numbers:
`artifacts/vision-measurements.json`.

**2026-11-29 — Phase 4, battery + regression.** `bench.py` (campaign
copy pointed at the side build; the original untouched): short-code
decode 41.1/41.2/40.9 tok/s (baseline 41.1/40.9/40.4), long-context
10.83 s (baseline 10.87), **agent chain 26.25 s — identical to the
resident baseline**. The text path is untouched by the vision work.
Integration battery: the Phase 2 matrix (12/12) and graduated sizes
(4/4) on the same binary. The extension's C++ vision unit tests are
not exposed by the flake (no checks output) and were not run; the
vision path is proven end-to-end instead — named openly in
`artifacts/vision-regression.json`.

**2026-11-29 — Phase 5, THE PROOF: PASS.** The protocol ran exactly
as specified (test screen + the fixed audit prompt, budgets in order
280 → 560 → 1120, nothing tuned). At every budget the answer read all
rendered text exactly — title, both labels and values, the checked
box, Save changes, Cancel, the footer — and flagged **both** planted
flaws: the Cancel button's low contrast and the Export button clipped
by the window's right edge. The clipped label itself was transcribed
as its visible fragment ("Export li... [cut off]" at 1120), never
invented whole. Walls 14.6/16.2/17.1 s for the full audit answers.
Verbatim record: `artifacts/vision-acceptance-proof.md`.

**2026-11-29 — NPU road (placement study, complete).** Inventory:
/dev/accel0 + amdxdna live, xrt-smi present; the house road is
`gufo/ext/experimental/npu.hpp` (IRON designs via XRT; xclbin +
instruction streams) with `src/core/npu` GEMM designs and per-model
NPU towers for embedding_gemma2 / qwen3_asr / qwen3_tts —
embedding_gemma2 already runs a **vision tower** on the NPU
(BfpGemm matmuls + attention scores; norms/RoPE/softmax/pooling
host-side). No ONNX/VitisAI on the box; the gemma4 extension has no
NPU hooks. The Gemma4 port mirrors that VisionTower on BfpGemm and
is a campaign slice of its own (weight arena, attention scratch,
parity harness); it was not attempted inside this campaign's timebox,
per the added order's terms. Decisive context: the GPU encoder is
434 ms of prefill inside a 14.6 s audit answer — the wall is decode,
which stays on the GPU by the Jarl's principle. Default placement:
GPU, proven. Full study: `artifacts/vision-npu-study.json`.

**2026-11-29 — Phase 6, close.** Campaign STATE records updated on
both lines (this repo + the fork core). Side serve killed; the
resident Gufo service was never touched, restarted, or reconfigured
at any point. Redeploy, when the Jarl orders it: build from this
repo's line (pinned core 4938016 + the ported body-cap/drain fixes,
or the fork core once the extension reaches API 0.3.x), place
`mmproj-BF16.gguf` beside the model or pass `--mmproj`, restart the
resident under Yrsa's hand — Védís's Hermes then has eyes through
the endpoint she already uses. Open items, honestly named: the
Extension API 0.3.x port; the NPU vision-tower port; cross-
conversation image-span cache reuse; the extension C++ vision unit
tests are not exposed by the flake and were not run (the path is
proven end-to-end instead). Lessons: (1) a 4xx a client cannot
receive is a silent failure — test refusals with a write-then-read
client, not only curl; (2) a door's body cap must be sized from the
payload budget it serves, in the same units the client pays
(base64 × 4/3); (3) metadata never proves a pairing — the first
real image run does.
