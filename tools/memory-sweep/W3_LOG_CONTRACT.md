# W3 — Ladder Observability Recon + Log Contract (MC9, M5 acceptance sweep)

Author: MC9-W3, 2026-12-18 ~23:57 EST. Status: STAGING contract for the M5
acceptance sweep (fixtures 32k/128k/262k/500k). LIGHT recon only: source
greps and file reads on purpleraider (homelink-775910), repo `~/src/gufo-dev`
at campaign main f8f66f7a. No engine run, no build, no GPU work, resident
supervisor untouched. Companion: `W2_SAMPLER_CONTRACT.md` in this directory
(sampler CSV, run-dir and time-join rules — this file adopts them, §3).

Status tags used in §2: EXISTS (in source today, verified by grep/read) /
MC4-CONTRACTED (MC4 section, UGLA_MEMORY_SWARM_STATE.md, 2026-12-18 23:51 EST) /
MC5-CONTRACTED (MC5 interface proposal, same file/date) /
MC6-EXPECTED (implied by MC6's crew brief in the swarm state file — KV dtype
at admission only, KV shed 1 GiB/step oldest-first system-prompt pinned,
context trim LAST never silent; NO exact log format has been posted by MC6
as of this writing) / MISSING (no such line in source today).

## 1. What exists today (verified, file:line in ~/src/gufo-dev)

### 1.1 The one log sink: serve-path Logger -> stderr

- `src/core/logging/logging.cpp:129-143` — `Logger::Log` builds one line and
  writes it to `std::clog` (stderr) under a mutex, flushed per line. There is
  NO file sink, rotation, or journal integration in the serve Logger.
- Line prefix (`logging.cpp:56-66,137-142`):
  `YYYY-MM-DD HH:MM:SS [LEVEL] [component] <message>` — `system_clock`, LOCAL
  time (`LocalTime`), SECOND resolution only, no timezone offset, no
  monotonic field, no sub-second field. Colour codes only if stderr is a TTY
  and `NO_COLOR` unset (`logging.cpp:132-136`) — a redirected capture file
  is plain text.
- Levels: debug/info/warn/error (`logging.cpp:90-123`); process threshold
  default kInfo, set by `--log-level` / `-v/--verbose`=debug in
  `src/cli/serve/serve.cpp:1088` (help at serve.cpp:227-282). DEBUG lines
  below are invisible at the default level — this decides §3's log level.
- `Logger::MemoryStatus()` (`logging.cpp:165-171`) appends only
  `rss_mib=… host_available_mib=…` (from /proc/self/status VmRSS and
  /proc/meminfo MemAvailable). It carries NO GTT used, NO used_frac, NO PSI.
  Richer GPU fields exist only on load lines: `GpuMemoryStatus()`
  (`src/cli/serve/serve.cpp:64-82`: `gpu_device_free_mib/total_mib`,
  `gtt_used_mib/gtt_total_mib`).
- Resident wrapper note (NOT the sweep's road, supervisor untouched):
  `tools/gufo-resident/README.md:97` documents an optional `GUFO_LOG_FILE`
  (rotating 5 MB x3) for the resident tooling, default stderr/journal. The
  plain serve binary the sweep launches has no such option; §3 captures its
  stderr directly and never uses journalctl.

### 1.2 Engine-direct logging: no structured channel

- Model/engine code does not log through `Logger`. Direct paths found are
  unstructured `fprintf(stderr, …)` in kernel/stub code, e.g.
  `src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_ggml_stubs.hip.cpp:42,52,99`
  and `qfn_mmq.hip.cpp:16-117` (error/assert text only, no `event=` fields).
- Two structured exceptions, neither ladder-related:
  `src/models/deepseek_v4_flash/engine.cpp:550` `event=session_state …` and
  `src/core/diagnostics/gpu_queues.cpp:152,173` `event=queue_budget …` /
  `event=queue_budget_exceeded …`.
- Consequence: any ladder line the sweep parses MUST come from the serve
  path (scheduler/runner/governor sites via `Logger`), because that is the
  only channel with the §1.1 prefix/timestamp. Engine-direct runs without
  the serve path emit none of the §2 lines.

### 1.3 Existing `event=` lines relevant to the sweep (all serve path)

| Line (fields as in source) | Site | Level / component | Note |
|---|---|---|---|
| `event=admitted request=… client_id=… queued=… client_queued=… prompt_tokens=… max_tokens=…` | `src/cli/serve/text_generation_scheduler.cpp:3311` | DEBUG [scheduler] | Admission success. NO dtype field (see §2.5). |
| `event=admission_refused reason=… queued=… [client_queued=… \| required_bytes=… remaining_bytes=… \| limit=…] client_id=…` | `text_generation_scheduler.cpp:3279` | DEBUG [scheduler] | `reason=insufficient_memory` is the only memory refusal today. |
| `event=backpressure request=… reason=… buffered_bytes=… piece_bytes=… request_limit_bytes=… total_bytes=…` | `text_generation_scheduler.cpp:332` | DEBUG [scheduler] | Output-buffer backpressure, NOT memory-pressure ladder. Do not parse as a rung. |
| `event=state_wait / state_wait_end / state_resumed / state_paused / state_preempted request=… prompt_tokens=… generated_tokens=… chargeable_bytes=… [wait_ms=…]` | emitted by `LogStateWait`, `text_generation_scheduler.cpp:1395-1410`; call sites :1427 (state_wait_end), :1468 (state_resumed), :1484 (state_paused), :1498 (state_preempted), :1609 (state_wait) | INFO [memory] | The existing bounded-wait family MC4's pause-wait builds on. EXISTS, but it is per-request state wait — NOT a rung transition and NOT `state_wait_bound_exceeded` (§2.2). |
| `event=sessions_share_state sessions=… context=… full_context_sessions=… shared_state_bytes=…` | `src/cli/serve/text_model_runner.cpp:305` | INFO [memory] | Ledger promise cap installed at startup (`SetPromiseCap`, runner :300-312). Startup only; no re-issue logging exists for MC4's cap refresh. |
| `event=ram_cache_trimmed requested_bytes=… capacity_bytes=…` (prefixed `schema=component-cache-v1`) | `text_model_runner.cpp:384` | WARN [cache] | Component/RAM cache budget trim at startup. NOT a context trim (§2.4) — parser must not match it as one. |
| `event=ram_cache_refused sessions=… budget_bytes=… …` | `text_model_runner.cpp:367` | WARN [cache] | RAM cache budget exhausted at startup. |
| `event=expert_cache_release shortfall_bytes=… released_bytes=… cache_bytes=… ms=… floor_bytes=… …` / `event=expert_cache_restore raised_bytes=… …` | `text_model_runner.cpp:456 / :478` | WARN/INFO [cache] | Expert-cache release/restore under host pressure. Closest existing shed-like behaviour, but it is NOT the MC6 KV shed (§2.3). |
| `event=load_started kind=… artifact=… <MemoryStatus>` / `event=load_completed kind=… elapsed_ms=… monotonic_us=… …` / `event=load_failed …` | `src/cli/serve/serve.cpp:86 / :103 / :94` | INFO/INFO/ERROR [loader] | Run start anchors (§3). `monotonic_us` = steady_clock epoch µs. |
| `event=listening monotonic_us=… address=http://…` | `src/cli/serve/http_server.cpp:1427` | INFO [server] | Serve-ready anchor (§3). |
| `event=options host=… port=… … log_level=…` | `src/cli/serve/serve.cpp:1113` | INFO [server] | Records the run's log level in-band. |
| `event=shutdown_requested signal=…` / `event=terminated reason=…` | `http_server.cpp:1415` / `serve.cpp:160` | INFO/ERROR [server] | Run stop anchors (§3). |
| `request=… event=completed method=… path=… status=… duration_ms=… outcome=… rss_mib=… host_available_mib=…` | `logging.cpp:195` via `Logger::LogRequest` | INFO/WARN/ERROR [http] | Per-request completion; useful cross-check, no memory-budget fields beyond MemoryStatus. |

### 1.4 Verified absences (grep over src/ + include/, 2026-12-18 ~23:57 EST)

Zero hits for each of: `pressure_rung`, `PressureRung`, `PressureGovernor`,
`SHED_1`, `SHED_2`, `state_wait_bound`, `psi_some`, `/proc/pressure`,
`pass_width`, `micro_batch`, `kv_shed`, `context_trim`,
`trim_to_checkpoint`, any KV/cache dtype-at-admission logging
(`q8_0`/`q4_0` near serve admission: none). The governor, ladder, and MC6
KV policies do not exist in source yet — every §2 line tagged MISSING is
missing because the emitting code itself has not landed, not because of a
log-level or capture problem.

## 2. The exact log lines the sweep will parse

General parse rule for all lines below: match on the Logger line
`^<YYYY-MM-DD HH:MM:SS> \[(INFO|WARN|ERROR|DEBUG)\] \[<component>\] event=<name> …`
with fields as space-separated `key=value` tokens in the order shown.
Field values contain no spaces (existing house style, §1.3).

### 2.1 Ladder rung entry AND exit — MC4-CONTRACTED / MISSING

```
event=pressure_rung from=<RUNG> to=<RUNG> used_frac=<float> psi_some=<float>
```

- Source: MC4 contract, verbatim: "Every transition logs one line:
  `event=pressure_rung from=… to=… used_frac=… psi_some=…`." Thresholds:
  NORMAL->WATCH enter >0.85·T / exit <0.78·T; WATCH->SHED_1 enter >=0.92·T /
  exit <0.82·T; SHED_1->SHED_2 enter >=0.95·T / exit <0.85·T, exits dwell-
  sustained (MC4 section). This ONE line is both entry and exit: entry into
  rung X = a line with `to=X`; exit/downshift = the next line whose `to=` is
  a lower rung (ultimately `to=NORMAL`). The sweep counts a rung as ENTERED
  on its `to=` line and EXITED on the following transition line; dwell time
  = difference of the two lines' Logger timestamps (1 s resolution, §3).
- RUNG tokens: the sweep expects exactly `NORMAL`, `WATCH`, `SHED_1`,
  `SHED_2` (MC5's spellings, swarm state MC5 section; the tasking's own
  spellings). AMBIGUITY FLAGGED: MC4 names the C++ enum
  `PressureRung { kNormal, kWatch, kShed1, kShed2 }` and does not specify
  the log spelling. If the implementation logs the enum spellings
  (`kWatch`, `kShed1`, …) the sweep parser will NOT match. MC4/MC5 must
  emit the §2.1 tokens, or MC9 amends this contract before M5 is armed.
- `used_frac` = used fraction of T at the transition (MC4: usage =
  1 − headroom/T). `psi_some` = PSI memory some avg10 (MC4 HeadroomSnapshot
  carries PSI some/full avg10 + stall-µs delta rate; the contracted line
  names only `psi_some` — the sweep parses only that field).
- Unspecified by MC4, sweep assumptions (flagged for MC4 ratification):
  component = `memory` or `governor`, level = INFO. §3 runs at debug level,
  so either level is captured; the parser does not filter on component.
- Related MC5 publication — MC5-CONTRACTED / MISSING as a log line: MC5
  proposal item 4 publishes `{rung, usage_fraction_of_T, entered_at}` to
  MC6 on EVERY evaluation (not just transitions). No log format is
  contracted for it and the sweep does NOT parse it; per-evaluation rung
  state between transitions is reconstructed from §2.1 lines + the sampler
  CSV, never assumed logged.
- MC5 actuator actions — MC5-CONTRACTED (behaviour) / MISSING (log line):
  pass-width cap ÷2 (floor 128) at SHED_1, micro-batch cap ÷2 (floor 1) at
  SHED_2, `admission_hold` raised at usage >= S. No log line is contracted
  for any of these. The sweep infers them ONLY from the §2.1 transition
  that caused them; it must not claim a cap was applied from the log alone.

### 2.2 Bounded pause-wait escalation — MC4-CONTRACTED / MISSING

```
event=state_wait_bound_exceeded
```

- Source: MC4 contract, verbatim in substance: a request paused past the
  configurable `max_state_wait` escalates (shed request toward MC6, else
  honest retryable failure) "and logs `event=state_wait_bound_exceeded`".
  No fields are contracted; the sweep parses the bare event token and
  joins it by timestamp. It is distinct from the EXISTS §1.3
  `state_wait/state_paused/state_resumed` family, which the sweep also
  records as context for any bound-exceeded event in the same window.

### 2.3 KV shed steps — MC6-EXPECTED / MISSING

No exact line has been posted by MC6. MC6's brief (swarm state crew list):
KV shed in 1 GiB steps, oldest-first, system-prompt pinned. For the sweep
to verify "1 GiB/step, oldest-first, pinned" from logs, MC6's line MUST
carry at minimum the fields in this W3-proposed template — PROPOSED BY W3,
NOT YET MC6-RATIFIED; MC9 amends this section when MC6 posts its format,
and M5 does not arm on the shed check until it is ratified:

```
[PROPOSED] event=kv_shed step=<n> freed_bytes=<bytes> session=<id> oldest_first=1 system_prompt_pinned=1 rung=<RUNG>
```

- EXISTS-but-NOT-this (§1.3, parser exclusions): `expert_cache_release`,
  `component_text_cache.cpp:1232 event=state_lending sheds=…` (state lending
  counter, not a KV shed step). Neither may be counted as a shed step.

### 2.4 Context trim (LAST, never silent) — MC6-EXPECTED / MISSING

No exact line has been posted by MC6. MC6's brief: context trim is the LAST
resort and "never silent" — that policy itself requires a log line, so the
sweep expects one; format unratified. W3-proposed minimum template
(PROPOSED, not ratified):

```
[PROPOSED] event=context_trim session=<id> tokens_before=<n> tokens_after=<n> checkpoint=<id|none> rung=<RUNG>
```

- Parser exclusion: `event=ram_cache_trimmed` (§1.3, text_model_runner.cpp:384)
  is a startup RAM-cache budget trim and must NEVER be counted as a
  context trim. A run whose only "trim" lines are `ram_cache_trimmed`
  has, for sweep purposes, NO observed context trim.

### 2.5 Admission dtype — MC6-EXPECTED / MISSING (dtype field); admission lines EXIST without it

- MC6's brief: KV dtype is chosen at admission only. MC5 proposal item 4
  names the intended thresholds MC6 subscribes to: 0.80·T fp16->q8_0,
  0.88·T ->q4_0, q4_0 at SHED_2 (MC5 proposal, not yet MC6-ratified).
- Today the only admission lines are §1.3 `event=admitted` /
  `event=admission_refused` (DEBUG, scheduler) and NEITHER carries a dtype
  field; grep found no dtype-at-admission logging anywhere in the serve
  path (§1.4). So today the sweep can observe THAT admission happened,
  never WHICH dtype was admitted.
- W3-proposed minimum (PROPOSED, not ratified): the MC6 implementation
  either extends the existing line or adds one line at admission:

```
[PROPOSED] event=admitted … kv_dtype=<fp16|q8_0|q4_0> used_frac=<float> rung=<RUNG>
```

  Until ratified and landed, the M5 admission-dtype check is recorded as
  `indeterminate (no log source)`, never passed or failed from silence.

### 2.6 Summary table

| Sweep check | Log line | Status |
|---|---|---|
| Rung entry/exit (NORMAL/WATCH/SHED_1/SHED_2) | `event=pressure_rung from=… to=… used_frac=… psi_some=…` | MC4-CONTRACTED / MISSING |
| Pause-wait bound escalation | `event=state_wait_bound_exceeded` | MC4-CONTRACTED / MISSING |
| Per-evaluation rung publication | (MC5->MC6 in-process publication) | MC5-CONTRACTED / MISSING as log |
| Pass-width / micro-batch caps, admission_hold | (no line contracted) | MC5-CONTRACTED behaviour / MISSING log |
| KV shed step | §2.3 template | MC6-EXPECTED / MISSING, format unratified |
| Context trim | §2.4 template | MC6-EXPECTED / MISSING, format unratified |
| Admission dtype | `kv_dtype=` on/near `event=admitted` | MC6-EXPECTED / MISSING field |
| Admission occurred / refused | `event=admitted`, `event=admission_refused` | EXISTS (DEBUG only) |
| Per-request state wait family | `event=state_wait*` via LogStateWait | EXISTS (INFO) |
| Run anchors | `load_started/load_completed/listening/shutdown_requested` | EXISTS (INFO) |

## 3. How the harness captures logs per depth (fixture) run

Adopts W2_SAMPLER_CONTRACT §1/§3 wholesale: one run directory per fixture
run, self-joining, same box, GPU flock held for the whole run.

```
RUN_DIR=~/src/gufo-f16-bench/memory-campaign/mc9/runs/<run-id>/
  engine-<fixture>-<run-id>.log        # this section
  sampler-<fixture>-<run-id>.csv      # W2 contract
  sampler-<fixture>-<run-id>.stdout.log
  manifest-<fixture>-<run-id>.txt      # wall times + coverage, below
<fixture> in {32k,128k,262k,500k};  <run-id> = UTC YYYYMMDDTHHMMSSZ (W2 §1)
```

- Capture command (inside the flock, after the sampler is confirmed
  started per W2 §2): launch the serve binary in the foreground with BOTH
  streams merged into the engine log, at debug level:
  `gufo serve … --log-level=debug >> engine-<fixture>-<run-id>.log 2>&1`
  Rationale: Logger writes to stderr (std::clog, logging.cpp:142), engine
  stubs write to stderr, stdout is set unbuffered at serve.cpp:971 — one
  merged file preserves true emission order across all three. NO_COLOR is
  irrelevant to a file redirect (colour is TTY-gated) but the harness sets
  `NO_COLOR=1` defensively. Never capture via journalctl: a sweep serve
  process is not a systemd unit, and the resident supervisor is untouched.
- Log level is binding: `--log-level=debug` (equivalently `-v`). At the
  default info level, `event=admitted`, `event=admission_refused` and
  `event=backpressure` (§1.3) vanish and the admission check (§2.5) loses
  even its EXISTS half. The level is verifiable in-band from the
  `event=options … log_level=debug` line (serve.cpp:1113).
- Start/stop markers. In-band engine anchors, in expected order:
  `event=load_started` -> `event=load_completed` -> `event=listening`
  (serve ready; load may only begin after this line is seen in the log) ->
  … run … -> `event=shutdown_requested` or `event=terminated` (stop
  anchor). A log missing `event=listening` is a failed-start run, not a
  ladder result. Harness-side markers: before launching and after the
  process exits, the harness appends its own comment lines to the SAME
  log via the shell (`# mc9-run start fixture=<f> run=<id> wall=<date -Ins>`
  and `# mc9-run stop … exit=<code>`); `#`-prefixed lines cannot collide
  with Logger lines (which begin with a timestamp digit) and parsers skip
  them except as window bounds.
- Clock source and join with the sampler CSV. Three clocks exist and must
  not be conflated: (1) Logger prefix — box local `system_clock`, SECOND
  resolution, no offset (logging.cpp:56-66) — this is the timestamp of
  every §2 event; (2) `monotonic_us` (steady_clock) — present ONLY on
  `load_completed` and `listening`, used solely to order/verify startup,
  never joined to the CSV; (3) sampler CSV `ts` — box wall clock, 1 Hz
  (W2 §3). Join rule (mirrors W2 §3): same box, so (1) and (3) share a
  clock; an event belongs to the CSV row whose 1-second interval contains
  the event's Logger timestamp (floor to row `ts`); an event after the
  last row is attributed to the last row and flagged `partial=1`.
  Resolution honesty: rung dwell times and transition-to-CSV alignment
  are 1-second granular; no sub-second ladder claim is supported.
  The manifest records, via `date -Ins` at each transition: harness
  start, sampler start-marker seen, engine process start, `listening`
  seen, load end, engine exit, sampler stop-marker seen — plus
  `date +%Z%z` once per run, because Logger lines carry no offset and
  the manifest is the only record of which local offset they used.
- Stop procedure: harness stops the load, then shuts the serve process
  down through its normal signal path so `event=shutdown_requested`
  (http_server.cpp:1415) is emitted, waits for process exit and the
  `# mc9-run stop` marker, and only then stops the sampler (W2 §2,
  kill -INT) and releases the flock. If the shutdown anchor is missing
  after a bounded wait, the manifest records `engine_stop=unconfirmed`
  and the log tail is treated as possibly truncated — the run is
  analysable up to the last complete (newline-terminated) Logger line.
- Raw evidence rule: the engine log is never edited, filtered, or
  rewritten in place (mirrors W2 §5 for the CSV); analysis works on copies.

## 4. Open items for ratification before M5 arms

1. MC4: log spelling of rung tokens (§2.1 — NORMAL/WATCH/SHED_1/SHED_2 vs
   enum kNormal/kWatch/kShed1/kShed2), component name, and level for
   `event=pressure_rung` and `event=state_wait_bound_exceeded`.
2. MC6: post and ratify the shed-step (§2.3), context-trim (§2.4), and
   admission-dtype (§2.5) log formats, or counter-propose; until then
   those three sweep checks are `indeterminate (no log source)`.
3. MC5: confirm no log line will exist for pass-width/micro-batch caps
   and admission_hold, so the sweep claims them only by inference from
   §2.1 transitions (or contract lines for them).
4. All three checks re-verified against the integrated main before the
   first sweep run (per MC10 ledger: M5 fires last, on integrated main only).

## Sources

- Swarm state (MC4 contract, MC5 proposal, MC6 crew brief, MC10 ledger):
  goal hidden_files/UGLA_MEMORY_SWARM_STATE.md, 2026-12-18 23:51-23:53 EST.
- W2 sampler contract: this directory, W2_SAMPLER_CONTRACT.md (MC9-W2).
- Source on purpleraider, ~/src/gufo-dev: src/core/logging/logging.cpp;
  src/cli/serve/{serve.cpp,http_server.cpp,text_generation_scheduler.cpp,
  text_model_runner.cpp,component_text_cache.cpp,inference_backend.cpp};
  src/core/diagnostics/gpu_queues.cpp; src/models/deepseek_v4_flash/engine.cpp;
  tools/gufo-resident/README.md. Greps and reads listed in §1, run
  2026-12-18 ~23:55-23:57 EST via device.invoke system.run (read-only).
