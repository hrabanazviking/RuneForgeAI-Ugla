# Campaign state — RuneForgeAI Gemma4 extension line

House record for hrabanazviking/gemma4-gufo-extension, companion to
the Gufo core line (hrabanazviking/gufo-RuneForgeAI-Hacks-and-Experiments,
branch `yrsa/our-gufo`). House-only file: never donated (see the
charter's rule).

## Founded

- 2026-11-17: Volmarr forked franzmoca/gemma4-gufo-extension to
  hrabanazviking/gemma4-gufo-extension and seated this line under the
  same rules as the core line. Charter:
  `RUNEFORGEAI_MAD_DATA_SCIENTIST_GEMMA4_EXTENSION.md` at repo root.
- Upstream base at founding: a31ce42 ("fix(gemma4): honor reasoning
  budgets past the thought header").

## Branch map

- `main` — mirrors upstream; not our working line.
- `yrsa/our-gemma4` — THE running line: what we build, install, and
  live with. Our features win conflicts here.
- `donate/<feature>` — created only when a mature improvement is
  chosen for donation, based on upstream's current main, reshaped to
  upstream standards, house files absent (verified before push).

## Remotes (dev clone: purpleraider `~/src/gemma4-gufo-extension`)

- `origin` — franzmoca/gemma4-gufo-extension (upstream).
- `fork` — hrabanazviking/gemma4-gufo-extension (ours). Push the
  running line with an explicit refspec:
  `git push fork HEAD:refs/heads/yrsa/our-gemma4`, then verify with
  `git ls-remote fork`.

## House-only files (never donated)

- `RUNEFORGEAI_MAD_DATA_SCIENTIST_GEMMA4_EXTENSION.md`
- `campaign/STATE.md` (this file)

## Upstream sync road

Fetch `origin`, merge into `yrsa/our-gemma4`, resolve conflicts in
favor of our features, re-run the benchmark matrix, record the merge
here.

## Founding commission — KV-cache quantization (ready at Volmarr's word)

Recon on the core line (2026-11-17) established where the cache lives
in this extension and what the work is:

- `hip/executor.hpp` `struct KvCache`: one device allocation, bf16
  (uint16_t) rows, token-major; `CacheBytes()`/`CreateCache()` in
  `hip/executor.cpp`. Model shape: 30 layers; 25 sliding layers
  (8 KV heads x 256, ring buffer); every 6th layer global
  (2 KV heads x 512) with NO separate V projection — the V cache is
  the normalized K projection and keys are synthesized on the fly as
  rope(k_norm . V).
- Scope: (a) format field + block layout in KvCache/CacheBytes,
  (b) quantize-on-write in QkvPost (sliding layers first),
  (c) dequant-in-decode in the attention kernels, (d) a dequant-tile
  stage for the WMMA matrix-core prefill, (e) a designed answer for
  the derived-K global layers, (f) MoveKey + continuation-snapshot
  re-proof, (g) the full 512 / 4k / 16k benchmark matrix against the
  bf16 baseline (decode ~41-43 tok/s warm, pp2048 ~2981.8 t/s).
- Speed law: no decode regression beyond noise at any tested length;
  a mode that cannot meet it stays opt-in, never the silent default.
- Setting: `GUFO_KV_CACHE_TYPE` (f16 | q8_0 | q4_0), the Ollama way.
- Status: house founded; the campaign itself starts at Volmarr's word.

## Roadmap and minder (2026-11-17)

- Volmarr commissioned the build the same day the house was
  founded: full roadmap at `campaign/KV_Q8_ROADMAP.md` (Phases
  0-8, slices KV-01..KV-16, gates per phase).
- Progress ledger: `campaign/KV_PROGRESS.md` on this branch —
  the minder and every builder keep it current in the same
  commits that bank slices.
- A 10-minute keeper minder (job `gufo-kv-q8-keeper`) guards the
  campaign under Volmarr's keeper law: it checks the work is
  flowing, restarts stopped slices, and banks in roadmap order.
  It reports to Volmarr only at phase gates, at completion, or
  on a genuine blocker.
- Build lock: a builder holds `campaign/.kv-build.lock` (device
  side, uncommitted) while working; the minder observes only
  while a fresh lock and a live build/bench process exist.

## Relation to the core line

The resident service (`gufo-resident.service` on purpleraider, core
line) consumes this extension through the build flake in the dev
clone's parent tree. When this line changes, the core line's build
must be re-proven end to end (resting state, first-call load,
unload rules) before the new build is installed.

## Phase 5 REDO (2026-11-17)

Volmarr ordered a total redo of Phase 5 on a researched new
approach (bar: q8_0 prefill faster than f16 at 512/4096/16384,
probes byte-identical; loop until success). Plan banked at
`campaign/KV_PHASE5_REDO.md`; the KV-12 staging commit stays
as history with its gate open. Details in KV_PROGRESS.md.

## KV Q8_0 campaign -- CLOSED 2026-11-18

Roadmap campaign/KV_Q8_ROADMAP.md is complete as closed:
15 of 16 slices banked DONE (KV-01..KV-11, KV-13..KV-16);
KV-12 superseded by the Phase 5 REDO, whose raised-bar
speed gate was retired as a shipping gate by the owner's
Decision 3 (2026-11-18). Final state of the line:

- q8_0 KV cache is available via GUFO_KV_CACHE_TYPE=q8_0,
  proven correct (probes byte-identical to f16 at every
  gate; 20,909-token resident-service soak passed in both
  formats), 43 pct smaller than f16 (125,440 vs 220,160
  B/token), decode at parity, prefill at parity at 512/4k
  and ~3.2 pct behind at 16k.
- Production default on purpleraider is f16 (Decision 3);
  q8_0 is a proven opt-in, never a default.
- The pp16384 speed hunt continues outside this roadmap
  as a new line over Gufo core and this extension.
- Full evidence: campaign/KV_PROGRESS.md (Phase 8 section).

## Gufo Vision campaign (2026-11-29, branch yrsa/our-gemma4)

Commissioned by the owner: real vision input for the Gemma 4 26B
heretic install - robust, advanced, fast. Full record:
docs/models/gemma-4-26b-a4b/VISION-CAMPAIGN.md + artifacts/.

- The extension's vision (V1-V5) was already built; the house was
  missing the sidecar, the heretic pairing proof, and a hard door.
  Sidecar pinned + verified: unsloth mmproj-BF16.gguf @ c099eb48,
  sha256 41926ed5..., staged at ~/models/gufo-vision/ (never beside
  the live model). Pairing proven by real runs.
- Acceptance proof PASSED at budgets 280/560/1120: all rendered
  text read exactly, both planted flaws flagged (low-contrast
  Cancel; clipped Export). Door matrix 12/12. Regression identical
  to baseline (bench chain 26.25 s, decode ~41 tok/s).
- One core defect found and fixed on the fork core line
  (gufo-RuneForgeAI-Hacks-and-Experiments e5fcda1d): serve llm body
  cap 8 -> 32 MiB + bounded drain so a head rejection reaches
  write-then-read clients as a 4xx, not a reset. The proof build
  used this extension's pinned core 4938016 with the same fixes
  ported.
- RESOLVED (2026-12-02, Gufo F16 campaign Phase 2,
  F16-035…F16-046): the API gap is CROSSED. The house line was
  ported forward to Extension API 0.3.56 (mainline core
  ~/src/gufo-dev @ e4a8857b): F16-038 mechanical port @ 08692b98,
  F16-039 semantic deltas S1–S15 @ 487b3c98; parity proven in
  F16-040 (PARITY.md; sole filed gap GAP-F16-040-1 — core 0.3.56
  removed TextSpeculativeBackend::kLookup, so serve lookup
  speculation is core-side restoration only; the resident runs
  MTP, not lookup). Integration (F16-041), side-instance dress
  rehearsal (F16-042: byte-identical, parity-or-better, rollback
  proven, vision door accepts) and soak (F16-044: verdict
  STABLE) are banked; the consolidated crossed line is branch
  yrsa/f16-041-integration @
  487b3c989a6693c74c49299336bd16dbdbbff689, crossed binary sha256
  c839c400df61b2de72db9957a85d913d6848bfd2dc817bc5fc6f8e44be616a99.
  The redeploy itself (F16-045) has NOT happened and awaits
  Volmarr's explicit word at execution; the resident still runs
  the current build (binary gufo-wired-4938016, sha256
  66291eb5a6ec5114e3f891d1a85e97f3ee67f6c29fffe1d838f07722e3509549,
  API 0.2.14 core) — 0.2.14 is now the RESIDENT's API only, no
  longer the house line's target. **[UPDATE 2026-12-11,
  F16-176 Phase 10 close-out: the redeploy HAS since happened —
  F16-045R, executed 2026-12-10 on Volmarr's word: the resident
  now runs Ugla main @ ac806793 (binary gufo-main-ac806793,
  sha256 0eefc889c0ac18dbbd4154e500e47fb8536de6e890f98046b99bd008fc1b826c),
  supervisor pid 3207193, default model unchanged (26B Q8_0;
  Change B still not executed); the F16-045R rollback window is
  open until 2026-12-13 22:03 EST. Phase 10 (F16-165…176) is
  closed: 165–171 + 173 integrated into Ugla main @ ac806793,
  174/175 banked docs-only, F16-172 GATE FAIL carried open
  (red vision case `Red` vs the F16-097 baseline `OK: Red`;
  bisect across fe71fccb..ac806793 required before any
  re-baseline). Full record: F16-045R_RECORD.md +
  F16-176_RECORD.md in the F16 campaign folder.]** Full record: F16-046_RECORD.md
  in the F16 campaign folder; redeploy procedure:
  REDEPLOY_RUNBOOK.md (F16-043; its Change B, default-rung →
  F16, is unrehearsed — trigger T7 caveat applies).
- OPEN: NPU placement of the vision encoder - study complete
  (house XRT/IRON road + embedding_gemma2 vision-tower precedent);
  the port is its own slice. GPU remains the default placement.
- The resident Gufo service was never touched by the campaign.
