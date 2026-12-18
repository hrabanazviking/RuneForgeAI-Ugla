# Campaign State — RuneForgeAI Gufo Hacks

> **RECORDS CORRECTION (C7 records-integrity audit, 2026-12-18):** the statements in this file naming branch `yrsa/our-gufo` "the running line" and fork main as "upstream v0.34.0 (`800ce328`)" are STALE. As verified from disk at the audit: fork main is `34c8b15316269e2eb88fa78d2863176887f2b9c8`; `yrsa/our-gufo` (`d16d8c06`) is a direct ancestor of fork main, 653 commits behind, 0 unique; local `main` (`cac865df`) is 61 behind. The campaign lines (Qwen4, F16, Divya, GEM) run through fork main. Original text below is preserved unchanged as history.


House record for the RuneForgeAI hack line of Gufo. This document
lives **only** on our line. It is never donated (see "House-only
files" below). The line's charter is `RUNEFORGEAI_MAD_DATA_SCIENTIST_GUFO.md`
at the repository root — read it first; it governs everything here.

## Two-track governance (standing policy)

1. **Our line is sovereign.** Branch `yrsa/our-gufo` is the running
   line: the Gufo we build, install, and live with, shaped to
   RuneForgeAI's standards and needs alone, never to please upstream.
   It is also the proving ground where improvements mature under real
   use. Slices land here as clean commits.
2. **Upstream tracking.** The dev clone carries remote `upstream` =
   `https://github.com/gufo-org/gufo.git` (and `fork` = our fork).
   Sync road: `git fetch upstream`, merge upstream into
   `yrsa/our-gufo`, and on our line **our features win conflicts**.
   Repeat as upstream moves; record each sync here.
3. **Donation track (separate, later, no hurry).** A mature
   improvement chosen for donation gets its own branch
   `donate/<feature>` based on upstream's **current** main, with the
   improvement cherry-picked and reshaped to fully comply with
   upstream's standards, protocols, and style — no house-specific
   extras. No PRs are opened until a donation is ready. None exist
   yet: the default-model slice is based on a pinned dev revision
   ahead of upstream main, so a clean donate branch is not yet cheap;
   it waits until the reshaping is worth doing properly.

## House-only files (never on any donate/* branch or upstream PR)

- `RUNEFORGEAI_MAD_DATA_SCIENTIST_GUFO.md` (the charter itself)
- `campaign/STATE.md` (this document)
- `tools/gufo-resident/` house configuration values in the unit
  template (the supervisor code itself is a donation candidate only
  after reshaping; the charter and this doc never are)

**Donation procedure, hard step:** before any `donate/*` branch is
pushed or any upstream PR is opened, verify that the charter and all
house-only files are absent from it.

## Branch map

| Branch | Base | State |
|---|---|---|
| `yrsa/default-model-setting` | pinned dev rev `49380168782f37d3967c3687ea07d7c78d86b3b9` | Phase 1, commit `4f737379` — kept as the slice record |
| `yrsa/our-gufo` | `yrsa/default-model-setting` | **the running line** — Phase 1 + Phase 2 |
| `donate/*` | upstream main (future) | none yet |

Fork main is upstream v0.34.0 (`800ce328`); our line is based on the
newer pinned dev revision the installed build uses, per the
commission. README.md is untouched on every branch, always.

## Phase 1 — default-model setting, the Ollama way (banked)

- New header-only helper `src/cli/model_env.hpp`: `GUFO_MODELS_DIR`
  resolves bare model names passed to `-m`; `GUFO_DEFAULT_MODEL`
  supplies the model when `-m` is absent (absolute path, or name
  resolved under the models dir); an unresolvable default fails with
  a clear named error; explicit `-m` always overrides; neither
  variable set = zero behavior change. Hooks in prompt/chat (shared
  parser), bench, and serve (llm branch only).
- `gufo diagnose` gained a `model_defaults` check reporting the
  effective models dir, default model, resolved path, and existence
  (PASS when unset or resolvable, WARN when set-but-missing).
- Documented in `docs/CLI.md` ("Model selection"). Diff: 169
  insertions, 0 deletions, 6 files. clang-format clean;
  `tools/ci/check-docs.py` passed.
- Verified end-to-end against the rebuilt binary (full matrix: no
  vars legacy behavior; absolute default; name-only default under
  models dir; bogus default named error exit 2; `-m` override both
  ways; diagnose in all three states; gemma4 extension intact; Qwen
  template-pin behavior unchanged; bench pp2048 2981.80 t/s, tg128
  42.69 t/s under default env; serve answered `/v1/models` and a chat
  completion with the SSD default).
- Installed: nix profile on purpleraider now carries
  `/nix/store/cval4yddk750p012ipx4clcyxrhpn7lb-gufo-0-unstable-4f73737`
  (`gufo version development (4f73737)`).
- Persistent env on purpleraider: `GUFO_MODELS_DIR=/home/volmarr/models/gufo`
  and `GUFO_DEFAULT_MODEL=gemma-4-26B-A4B-it-heretic.Q8_0.gguf` in both
  `~/.config/environment.d/10-gufo.conf` and `~/.profile`. Bare
  `gufo prompt` proven with only those values in play (Paris, ~4.2 s
  load); the `~/.local/bin/gufo-gemma` launchers still work.

## Phase 2 — resident Ollama-mannered service (banked)

Design: one stdlib-only Python supervisor
(`tools/gufo-resident/gufo_supervisor.py`) owns the public surface
and the lifecycle; `gufo serve llm` runs as its private child on a
loopback port. The engine already spoke the full OpenAI surface, so
the supervisor fills exactly the gaps: the Ollama API, the lifecycle,
and the discipline below. Full operator documentation:
`tools/gufo-resident/README.md`.

- **Lifecycle.** No model at startup. First inference loads the
  default model (SSD, ~4.2 s). `keep_alive: 0` unloads immediately;
  20-minute idle unload (`GUFO_IDLE_UNLOAD=1200`); 30-minute
  residency ceiling refreshed by activity (`GUFO_KEEP_ALIVE=1800`);
  per-request `keep_alive` honored up to the ceiling; `-1` pins.
  Never unloads mid-generation. Timeouts are env-configurable.
- **API.** `/api/generate`, `/api/chat` (streaming NDJSON +
  blocking), `/api/tags`, `/api/ps`, `/api/show` (real GGUF metadata
  via a small built-in reader), `/api/version`, `/api/embed`
  (friendly 501 — text model), `/v1/models` (answered unloaded),
  `/v1/chat/completions`, `/v1/completions` (proxied). Models by
  name via the Phase 1 env settings.
- **Character prompt + Memory Forge lessons.** Pinned system prompt
  (`GUFO_SYSTEM_PROMPT` / `_FILE`) always first, never trimmed.
  Over-budget prompts drop the oldest middle messages, keep the
  pinned head + recent tail, and log the trim with counts — proven
  against the child `--trace`: dropped messages never reached the
  engine. Prefix reuse is the engine's own continuation cache —
  measured live: a repeat prompt reported `cached_tokens: 42` of 42.
  Honest gap: this build exposes no KV-quantization or
  flash-attention serve flags, so there is no q8_0-KV equivalent to
  enable; the continuation-cache RAM budget is capped at 8 GiB
  instead (`--cache-ram-bytes`).
- **Robustness.** 11-case malformed battery (bad JSON, wrong types,
  missing fields, unknown model, oversized body, unknown path,
  embed) — all friendly Ollama-shaped errors, service unharmed.
  Failed load (garbage GGUF) returns a friendly 500, service stays
  up, next call retries. Child SIGKILLed mid-service: reaper marked
  it unloaded within ~1 s, next chat reloaded and answered — no
  restart. Wedged generations are bounded by
  `GUFO_REQUEST_TIMEOUT_S`.
- **Strain + thermal.** Watcher samples amdgpu hwmon temperature
  (resolved by name), load average, MemAvailable every 5 s. Throttle
  at 83 °C / load 1.25×CPUs / MemAvailable ≤ 12 GiB: concurrency 1,
  token cap 1024, `X-Gufo-Throttled: 1` header; auto-release at
  78 °C. Proven with the `GUFO_THERMAL_FILE` test hook (fake 95 °C:
  ENGAGED logged, header present on a live answer; back to 45 °C:
  RELEASED logged) — the machine was not heated for the test.
- **Measured numbers (purpleraider).** Resting supervisor: RSS
  27,232 kB, ~0.3% CPU, no child, no model. First production call:
  5.48 s wall to a complete answer (spawn + ~4.2 s load + decode).
  Warm chat: ~43 tok/s decode class, consistent with Phase 1 bench.
  Test-rig shortened clocks proved the idle rule at 25 s and
  `keep_alive: 0` at once; production runs the real 1200/1800.

## The service (registered, Yrsa-managed)

- Unit: `gufo-resident.service` (system service, enabled at boot,
  authorized by Volmarr's explicit order for this service).
- Runs as user `volmarr`; ExecStart
  `/usr/bin/python3 /home/volmarr/.local/lib/gufo-resident/gufo_supervisor.py`
  (installed copy of the repo file).
- Binds **`127.0.0.1:11435`** (configurable via `GUFO_PORT`). Port
  11434 belongs to the machine's existing Ollama service, which this
  campaign did not touch; 11435 is ours.
- Pinned prompt file: `/home/volmarr/.config/gufo/system-prompt.txt`
  (seeded with a brief Yrsa persona; editable).
- Operate: `sudo systemctl stop|start|restart gufo-resident.service`;
  status `systemctl status gufo-resident.service`; logs
  `journalctl -u gufo-resident.service`.
- One leftover found and removed during Phase 2 verification: a
  `gufo serve` process from the Phase 1 serve test (port 18099) was
  still alive and holding the model; it was killed. Nothing else on
  the machine was touched; no other services were created.

## Verification ledger (where the proof lives)

- Phase 1 matrix + Phase 2 battery were run live against the built
  binaries on purpleraider on 2026-11-17; headline outputs are quoted
  in the campaign report to Volmarr of that date.
- Fork state is the ground truth: `git ls-remote` for
  `yrsa/default-model-setting` and `yrsa/our-gufo`.

## Addendum 2026-11-17 - no KV limits except by setting (order of Volmarr)

- Supervisor: GUFO_CACHE_RAM_BYTES now defaults to UNLIMITED.
  Unset, empty or off passes --cache-ram-bytes off to the engine
  child; a byte count is passed exactly as before. Garbage values
  log a warning and fall back to no cap. Verified live on
  purpleraider: child args show off when unset and the byte count
  when set; the resident service was re-verified end to end
  after restart (resting, load, keep_alive 0 unload, malformed
  request manners).
- This cap governs continuation and prefix checkpoint RAM, not
  the GPU KV cache (already governed by the session --context
  setting). No other hard KV ceiling exists in the supervisor
  or the engine.
- KV-cache quantization is PARKED pending the decision of
  Volmarr: recon found the cache is bf16-typed end to end in
  the separate gemma4-gufo-extension repo (three attention
  paths incl. WMMA matrix-core prefill reading the cache
  directly; derived-K global layers) - true q8_0 KV is an
  attention-core kernel campaign against the extension.

## Addendum 2026-11-18 - KV-14: GUFO_KV_CACHE_TYPE through the resident supervisor

- Supervisor resolves GUFO_KV_CACHE_TYPE (env_kv_cache_type):
  unset/empty = f16 (Decision 3: production KV is non-compressed;
  f16 is the default), f16|q8_0 accepted, anything else raises a
  clear named ValueError at startup -- never a silent fallback.
- _start_child sets GUFO_KV_CACHE_TYPE explicitly in the engine
  child env from the resolved config, not by ambient inheritance.
- Meta surface reports kv_cache_type: /api/version, /api/ps
  (loaded entry), /api/tags (per model).
- Verified live on purpleraider 2026-11-18 with the KV-14
  full-stack build (extension HEAD 2b61bc2, nix store
  lnb7f2iv...-gufo-0-unstable-4938016): resting meta reported
  f16; first call loaded the model and answered Paris;
  a systemd drop-in setting GUFO_KV_CACHE_TYPE=q8_0 plus restart
  reported q8_0 on all meta surfaces and a call answered Paris;
  drop-in removed, restart, f16 restored, service resting.
  Bad value proven at supervisor start: ValueError naming
  'bogus' (GUFO_KV_CACHE_TYPE: unknown KV cache type).
- Installed: supervisor copied to ~/.local/lib/gufo-resident/
  (byte-identical to the repo file); nix profile now carries
  the KV-14 build; gufo-resident.service (system unit) was
  restarted with sudo systemctl. Ollama :11434 untouched.

## Addendum 2026-11-24 - upstream sync (176 behind -> 0)

- Merged upstream/main (gufo-org/gufo) into yrsa/our-gufo:
  merge commit 86e9613d. Pre-merge head bd5abead (6 ahead / 176
  behind); post-merge 7 ahead / 0 behind.
- Exactly one conflict, as the daily round's simulation found:
  docs/CLI.md modify/delete - upstream's docs rework (#1090)
  renamed it to docs/cli.md. Resolution: the fork's Phase 1
  "Model selection" section (the GUFO_MODELS_DIR /
  GUFO_DEFAULT_MODEL --model resolution documentation, 18 diff
  lines) was transplanted word-for-word into docs/cli.md as a
  new "## Model selection" section between "## Commands" and
  "## Serving" (heading promoted ### -> ## to match the new
  document's section level; body verified byte-identical to the
  fork's original). docs/CLI.md deleted with the rename.
- Checks (real mode): tools/ci/check-docs.py PASSED (238
  markdown files, 854 links/anchors, zero broken). nix flake
  check: every check passed except checks.x86_64-linux.tests,
  where exactly 1 of 211 ctest cases failed -
  qwen_chat_template_test, assertion "Qwen3.8 look-alike
  template is rejected by hash". BASELINE VERIFIED: the same
  single test fails identically at the pre-merge head bd5abead
  (1 of 174 there) - it is the expected consequence of the
  fork's own deliberate allowlist removal in bd5abead, not a
  merge regression. The merge adds no new failures.
- Banked to fork (hrabanazviking/gufo-RuneForgeAI-Hacks-and-
  Experiments) yrsa/our-gufo with explicit refspec;
  ls-remote verified. NOT deployed: gufo-resident.service was
  not restarted and still runs the previously installed build;
  the merged tree is deploy-ready when a deploy is ordered
  through the gemma4-gufo-extension flake road as usual.

## Addendum 2026-11-26 - upstream sync (prepared 2026-11-25 merge + 17 more commits)

- Banked together: the 2026-11-25 prepared merge 6564865e (16 commits
  ahead of the fork remote, checks deferred by that round) and the
  2026-11-26 merge 783109fc of upstream/main (17 further commits,
  incl. upstream v0.37.0-era work and the dead-code refactor #1406).
- HAND-MERGE (auto-go, fork behavior preserved): upstream #1406
  removed DiagnosticReport::AddWarning as dead code, but the fork's
  Model Environment diagnose check (GUFO_MODELS_DIR /
  GUFO_DEFAULT_MODEL) is a live caller - the merged tree failed to
  compile (diagnose.cpp:292). Resolution c38643b7: AddWarning
  restored verbatim (declaration + implementation) in
  src/core/diagnostics/report.{h,cpp}; the fork check's behavior is
  unchanged byte-for-byte.
- Checks (real mode): tools/ci/check-docs.py PASSED (249 markdown
  files, 882 links/anchors). nix flake check: every check passed
  except checks.x86_64-linux.tests, where exactly 1 of 222 ctest
  cases failed - qwen_chat_template_test, the documented baseline
  failure (fork's deliberate allowlist removal), identical at the
  pre-merge heads. No new failures.
- Banked to fork yrsa/our-gufo with explicit refspec, ls-remote
  verified. NOT deployed: gufo-resident.service not restarted.

## Addendum 2026-11-27 - upstream sync (10 behind -> 0)

- Merged upstream/main (gufo-org/gufo) into yrsa/our-gufo:
  merge commit ad74a8af. Pre-merge head fbe6df5e (12 ahead /
  10 behind); post-merge 13 ahead / 0 behind. Clean merge,
  no conflicts; README.md untouched. Upstream brought the
  Rust safetensors header parser (#1393), Prometheus metrics
  for the embedding server (#1416, #1430), realtime voice /
  Open WebUI session work (#1422, #1426), Messages
  tool_reference fixes (#1404), and the Windows TheRock
  10.1.0 build move (#1410).
- Checks (real mode): tools/ci/check-docs.py PASSED (252
  markdown files, 882 links/anchors). nix flake check: every
  check passed except checks.x86_64-linux.tests, where
  exactly 1 of 224 ctest cases failed -
  qwen_chat_template_test, the documented baseline failure
  (fork's deliberate allowlist removal), identical at the
  pre-merge heads. No new failures.
- Banked to fork yrsa/our-gufo with explicit refspec,
  ls-remote verified. NOT deployed: gufo-resident.service
  not restarted.

## Addendum 2026-11-28 - upstream sync (27 behind -> 0)

- Merged upstream/main (gufo-org/gufo) into yrsa/our-gufo:
  merge commit 66b11c0b. Pre-merge head 24ed54f6 (14 ahead /
  27 behind); post-merge 15 ahead / 0 behind. Clean merge,
  no conflicts; README.md untouched. Upstream brought
  Inkling2 prefill/replay and DSpark calibration work,
  Qwen3 pre-tokenizer split support, ASR Prometheus metrics
  and shared VAD/ASR PCM decode, cache/remap fixes, and
  serve compatibility fixes (#1427-#1469).
- Checks (real mode): tools/ci/check-docs.py PASSED (255
  markdown files, 896 links/anchors). nix flake check: every
  check passed except checks.x86_64-linux.tests, where
  exactly 1 of 225 ctest cases failed -
  qwen_chat_template_test, the documented baseline failure
  (fork's deliberate allowlist removal), identical at the
  pre-merge heads. No new failures.
- Banked to fork yrsa/our-gufo with explicit refspec,
  ls-remote verified. NOT deployed: gufo-resident.service
  not restarted.

## Addendum 2026-11-29 - upstream sync (7 behind -> 0)

- Merged upstream/main (gufo-org/gufo) into yrsa/our-gufo:
  merge commit 9600b50a. Pre-merge head b2dcf6c1 (16 ahead /
  7 behind); post-merge 17 ahead / 0 behind. Clean merge,
  no conflicts; README.md untouched. Upstream brought the
  disk-cache cost-bounds series (#1471-#1480: disk checkpoint
  eviction and capture-refusal reasons, token-trie extraction
  for disk checkpoints, deeper-write waits) and the base64
  encode perf fix (#1466).
- Checks (real mode): tools/ci/check-docs.py PASSED (257
  markdown files, 899 links/anchors). nix flake check: every
  check passed except checks.x86_64-linux.tests, where
  exactly 1 of 227 ctest cases failed -
  qwen_chat_template_test, the documented baseline failure
  (fork's deliberate allowlist removal), identical at the
  pre-merge heads. 10 cases skipped. No new failures.
- Banked to fork yrsa/our-gufo with explicit refspec,
  ls-remote verified. NOT deployed: gufo-resident.service
  not restarted.

## Vision campaign core fix (2026-11-29)

- e5fcda1d (this branch): serve llm request-body default raised
  8 -> 32 MiB so chat image inputs can reach the core's own 20 MiB
  encoded-image budget (mirrors the serve image raise), and the
  Rust http_server drains a bounded remainder before returning a
  head rejection, so oversized requests get a delivered 413
  instead of a TCP reset for write-then-read clients. Found by the
  Gufo vision campaign's 12-case door matrix on purpleraider;
  graduated-size proof: 15.2 MB image reset -> 200, 21.1 MB image
  -> the image layer's 400, 33.7 MB body -> 413 delivered.
  Campaign record: gemma4-gufo-extension
  docs/models/gemma-4-26b-a4b/VISION-CAMPAIGN.md.
- FINDING: this core's Extension API is 0.3.56; the gemma4
  extension declares 0.2.14 and cannot configure against HEAD.
  The resident build (bd5abea) predates the bump. An extension
  API port is a named future slice, not part of the vision
  campaign. NOT deployed: gufo-resident.service not restarted.
