# W8 — M5 Sweep Harness Notes (MC9, Ugla Memory Campaign)

Worker: W8, MC9 crew. Date: 2026-12-19 (staging). Deliverable:
`m5-sweep.sh` in this directory. STAGING — the harness was written and
syntax-checked only (`bash -n` OK, `--dry-plan` exercised). NO engine run,
NO sampler run, NO build, NO GPU work was performed. `--dry-plan` is a
staging aid: it prints the step plan and executes nothing; it is not a
run and not proof of anything.

## Design decisions

- Serve path only (binding tasking; W1 SS5 soak146 shape): one
  `gufo serve llm` lifetime per depth carries UP -> DOWN -> IDLE.
  Launch line: `--host/--port/--model/--served-model-name` from
  sweep.env, `--context` = sweep.env `CONTEXT_<depth>` (depth + 8192
  margin, W16's derived pattern from W1 Q4-055), `--log-level=$LOG_LEVEL`
  (sweep.env LOG_LEVEL=debug; W3 binding), `GUFO_KV_CACHE_TYPE=f16`,
  `NO_COLOR=1`, both streams merged into the engine log (W3 SS3).
- Depths/labels: sweep.env DEPTHS is comma-separated
  (32768,131072,262144,524288); the harness normalises commas to spaces
  and maps labels positionally from FIXTURE_LABELS (32k,128k,262k,500k),
  with a hard-coded fallback map identical to those values.
- YaRN: driven by sweep.env `YARN_<depth>` (1 only for 524288), NOT by a
  depth>native heuristic — this matters because CONTEXT_262144=270336
  exceeds native yet YARN_262144=0. The 524288 launch adds
  `--enable-yarn`; its manifest records `yarn_serve=unverified`
  (serve-path YaRN for Qwen4 has no proof record on disk, W1 SS5c).
  OPEN: the run book must carry a pre-flight YaRN verification leg
  before the 500k depth is treated as proven.
- UP: the depth fixture is POSTed to /v1/chat/completions
  (temperature=0, seed=1234, max_tokens=UP_GEN_TOKENS=512) — prefill and
  the steady decode window are the SAME request, so decode is measured
  at depth, not on a re-prefill. usage.prompt_tokens is recorded in the
  manifest; the raw response JSON is kept per phase.
- DOWN (the way-down proof): post_chat is a short-lived python3 client;
  when it exits its connection is closed — the only session-close the
  serve HTTP path exposes (no close-session API was found in W1/W3).
  The harness then issues descending smaller-fixture sessions, then the
  `short` fixture, with DOWN_SETTLE_SECONDS settle waits and a
  MemAvailable drift sample per step, all inside the same serve
  lifetime. HONEST LIMIT: whether serve actually releases session/KV
  memory on client disconnect is exactly what the run must measure;
  the harness asserts nothing about it in advance.
- IDLE: IDLE_SECONDS of no load, drift sample, one short-fixture
  baseline probe (skipped + manifest-noted if no `short` fixture row).
- Sampler (W2): resolved at run time ($EVICT_SAMPLER ->
  EVICT_SAMPLER_BANKED_PATH -> gufo-m1-evict/gufo-dev
  tools/cache/evict-sampler.sh); started AFTER `event=listening`,
  start marker (`# evict-sampler start`) required BEFORE any load;
  stopped with kill -INT, stop marker required, else INT->TERM
  escalation + `sampler_stop=unconfirmed` in the manifest. Stop
  order at depth end follows W3 SS3: serve shutdown first (TERM,
  own-PID KILL only after STOP_TIMEOUT_S), then sampler stop, and
  the flock is released only at sweep exit.
- Logs/manifests (W3): run dir `runs/<run-id>/` (run-id = UTC
  YYYYMMDDTHHMMSSZ) holding engine-<label>-<run-id>.log,
  sampler-<label>-<run-id>.csv + .stdout.log,
  manifest-<label>-<run-id>.txt, drift-<label>-<run-id>.tsv,
  response-<label>-<phase>.json. Manifest: config echo (incl. CAP_GIB,
  all GATE_* keys if any, per-depth serve_context/yarn), phase
  boundaries and every transition stamped with `date -Ins`, plus
  `date +%Z%z` once (Logger lines carry no offset, W3 SS3).
- Preflight crash gates: sweep.env present; HOST/PORT/GGUF/GUFO_BIN
  set; binary executable; GGUF exists; uptime >= MIN_UPTIME_S (1800);
  MemAvailable > MIN_MEMAVAILABLE_GIB (100 GiB); CAP live re-read
  (below); sampler resolved + executable; fixtures manifest present;
  python3 + flock present. One flock on FLOCK_PATH
  (~/src/.gufo-sr-gpu.lock) held on fd 9 for the WHOLE sweep.
- CAP re-read (W16 binding): CAP_RECHECK_REQUIRED=1, so preflight
  FAILS while CAP_LIVE_LIMIT_PATH is empty in sweep.env, and fails on
  any live-vs-CAP_GIB mismatch once the path is named. This is a
  preflight failure, not a sweep FAIL, per W16.
- Abort tripwires (checked at every phase boundary and once per second
  during settle/idle waits): engine process lost; MemAvailable below
  ABORT_MEM_FLOOR_GIB (30 GiB, sweep.env); restore rate extreme —
  last complete sampler CSV row's `restore_count_per_s` (selected by
  header NAME per W2 SS3; `unavailable` rows skipped) above the abort
  threshold. On abort: no further load, sampler+serve stopped, logs
  kept, manifest marked `status=aborted` + `abort_reason`. A failed
  depth does not block later depths (never-block-banking); each depth
  is a fresh serve lifetime with its own manifest.
- Cleanup: EXIT/INT/TERM trap kills ONLY the harness's own
  SERVE_PID/SAMPLER_PID. No pkill/killall/systemctl anywhere; the
  resident supervisor is never touched.

## Dependencies

- W16 sweep.env — LANDED during this task (was absent at first read).
  Consumed keys include HOST, PORT, GGUF_PATH (alias chain GGUF ->
  MODEL_GGUF -> GGUF_PATH -> MODEL), DEPTHS, FIXTURE_LABELS,
  NATIVE_CONTEXT, CONTEXT_<depth>, YARN_<depth>, LOG_LEVEL, FLOCK_PATH,
  MIN_UPTIME_S, MIN_MEMAVAILABLE_GIB, ABORT_MEM_FLOOR_GIB, CAP_GIB,
  CAP_RECHECK_REQUIRED, CAP_LIVE_LIMIT_PATH, THRASH_PER_S,
  EVICT_SAMPLER / EVICT_SAMPLER_BANKED_PATH. GAP: sweep.env has NO
  gufo-binary key — the harness requires GUFO_BIN (env or a future
  sweep.env key); preflight fails until W16/runbook names the binary
  (W1 noted the soak145 build binary is not on disk; the integrated-
  main build path must be fixed at arm time).
- W6/W7 fixtures — NOT landed yet: `fixtures/` does not exist. The
  harness codes against `fixtures/manifest.tsv`, tab-separated,
  header row, columns name,tokens,path,sha256; per-depth fixture is
  selected by label name (32k/128k/262k/500k) and its sha256 is
  verified against the manifest before use (mismatch = abort that
  depth). DOWN/IDLE additionally expect a row named `short`
  (W4's prompt_short0128 design); if W6/W7 name it differently, only
  fixture_by_label's caller argument changes.
- MC1 evict-sampler — NOT landed (W2 SS0): preflight fails with
  `evict-sampler unresolved` until it banks; correct per W2 SS5
  (never run a fixture unsampled).
- W5/W16 gate values: ladder/KV/gate fractions in sweep.env are
  echoed into manifests (GATE_* generic echo) but the harness does
  not judge ladder verdicts — judging is the checker's job; several
  W5 parameters are PROPOSED pending MC8 ratification (sweep.env
  comments), so no verdict logic is baked in here.

## Open items

- O1 GUFO_BIN: no binary key in sweep.env; name the integrated-main
  build binary before M5 arms.
- O2 CAP_LIVE_LIMIT_PATH: empty in sweep.env; preflight will fail
  (by W16 design) until the live-limit source is named.
- O3 Restore-rate abort threshold: sweep.env defines THRASH_PER_S=50
  as a LADDER trigger (sustained 5 s), not an abort bound. The harness
  abort tripwire defaults to 10x THRASH_PER_S (=500/s, single-row)
  labelled `restore_rate_source=harness_default_10x_thrash` in every
  manifest; set RESTORE_RATE_MAX_PER_S in sweep.env to override.
  MC8/W16 should ratify or replace this default.
- O4 (RESOLVED during staging) Stop order was sampler-first in the
  first draft; swapped to W3 SS3 order (serve shutdown, then sampler)
  in run_depth, abort_run, and the cleanup trap before delivery.
- O5 Fixture token counts vs depth: W4 designs fixture targets as
  exact token counts (32768/131072/262144/500000) while serve
  contexts are depth+8192; UP_GEN_TOKENS=512 decode must fit the
  margin (500000 + 512 <= 532480 OK; 262144 + 512 <= 270336 OK).
  If W6/W7 fixtures instead carry tokens == context, reduce
  UP_GEN_TOKENS accordingly.
- O6 Chat-template delta: W4 measured +13 tokens (chat vs raw) for
  Gemma; Qwen4's delta is unmeasured. The tasking binds the harness
  to /v1/chat/completions, so manifest prompt_tokens (server-
  reported) is the authoritative depth record for each UP leg.
- O7 Sampler runs under sudo (W2 spec form); sudo must be
  non-interactive for the harness user at arm time, and kill -INT is
  delivered to the sudo PID — verify signal forwarding to the sampler
  child in the pre-flight leg; if it does not forward, the stop-marker
  wait will flag sampler_stop=unconfirmed (handled, not silent).

## Verification performed (this staging task)

- `bash -n m5-sweep.sh` -> OK.
- `m5-sweep.sh --dry-plan` -> prints config as resolved from the real
  sweep.env (host/port/GGUF from file; GUFO_BIN shown UNSET) and the
  full per-depth plan, incl. 500k -> --context 532480 --enable-yarn;
  created no runs/ directory and no other files.
