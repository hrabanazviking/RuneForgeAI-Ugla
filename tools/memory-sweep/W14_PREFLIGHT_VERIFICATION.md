# W14 — M5 Harness Preflight Failure-Mode Verification (MC9, Ugla Memory Campaign)

Worker: W14, MC9 crew. Date: 2026-12-19 ~00:13–00:25 EST (purpleraider,
homelink-775910). STAGING, light work only: file reads, the harness's own
preflight executed in isolation (method below), one `--dry-plan`. NO engine
run, NO sampler run, NO build, NO GPU work. The resident supervisor
(gufo_supervisor.py, pid 1873) was never touched.

## HEADLINE — two tasking premises are STALE; the harness still cannot run

The overall preflight verdict today is FAIL (exit 1), on exactly two gates:
GUFO_BIN unset (O1) and fixtures manifest missing (W6/W7). The harness
cannot proceed toward a real run. BUT two of the four dependencies the
tasking expected to be missing are NO LONGER missing, so their gates now
PASS. Flagged here per orders (a check passing unexpectedly is reported,
not silently absorbed):

- **P-1 — EVICT_SAMPLER has landed on disk.** `/home/volmarr/src/gufo-m1-evict/tools/cache/evict-sampler.sh`
  exists, is executable (16923 bytes, mtime 2026-12-19 00:05), committed
  clean on local branch `yrsa/m1-evict-sampler` at `98117b85`. W2 SS0 /
  W8's "NOT landed" state is superseded. CAVEAT: `git ls-remote fork
  refs/heads/yrsa/m1-evict-sampler` returns EMPTY (exit 0, no ref) — the
  branch is NOT yet pushed to the fork (commit message: "MC1 banks after
  review"). Preflight's sampler gate checks only on-disk executability,
  so it passes; run-book SS2(f) banking evidence is not yet complete.
- **P-2 — CAP_LIVE_LIMIT_PATH is no longer empty (O2 premise stale).**
  sweep.env line 34 already names `/sys/kernel/debug/dri/0000:c4:00.0/amdgpu_gtt_mm`
  (wired after W16's notes were written; W8's script comment records it as
  coordinator-named, live-verified 2026-12-19). The live `size:` field
  reads exactly 85899345920 bytes = 80 GiB == CAP_GIB, so the CAP gate
  passes today (see check 4).

## DEFECT D1 — no preflight-only mode exists

`--dry-plan` does NOT run preflight: it prints the plan and exits 0
(verified below) even with GUFO_BIN unset and the fixtures manifest
absent. The only path that executes `preflight()` is the bare invocation,
whose `main()` proceeds straight into the sweep if preflight passes.
There is no safe "run preflight only" mode in the harness as delivered.
Recommendation: add a `--preflight` subcommand that runs `preflight()`
and exits with its status (see W14_WIRING_CHECKLIST.md step 6).

Method used here instead: the script's own code was executed up to (not
including) the `main "$@"` line (line 535), extracted verbatim to
/tmp/w14-preflight-only.sh with `preflight; echo PREFLIGHT_EXIT=$?`
appended, run with SWEEP_ENV and FIXTURES_DIR pointed at the real mc9
paths. This runs the harness's real config resolution + real preflight()
and structurally cannot start a run, acquire the flock, or create runs/
(all of that lives in main(), after preflight). The delivered
m5-sweep.sh was not modified.

## Per-check evidence

### Check 1 — EVICT_SAMPLER unresolved (tasking item 1): **PASSES today (P-1)**
- `ls -la /home/volmarr/src/gufo-m1-evict/tools/cache/evict-sampler.sh`
  -> `-rwxr-xr-x 1 volmarr volmarr 16923 Dec 19 00:05` (executable).
- Fallback path `~/src/gufo-dev/tools/cache/evict-sampler.sh`: absent
  (ls: No such file or directory) — resolution lands on the banked path.
- `find /home/volmarr/src -maxdepth 5 -name '*evict-sampler*'` -> only the
  banked path above.
- In the worktree: branch `yrsa/m1-evict-sampler`, HEAD `98117b85`,
  `git status --porcelain -- tools/cache/evict-sampler.sh` empty (clean).
- `git ls-remote fork refs/heads/yrsa/m1-evict-sampler` -> empty, exit 0:
  branch NOT on the fork yet.
- Contract surface present in the script (read-only grep):
  `# evict-sampler start` printed at line 374, `# evict-sampler stop` at
  line 107 (trap), matching W2 SS2 markers.
- Preflight emitted NO sampler FAIL line; --dry-plan resolved
  `sampler=/home/volmarr/src/gufo-m1-evict/tools/cache/evict-sampler.sh`.

### Check 2 — GUFO_BIN unnamed (O1): **FAILS CLEANLY**
- `grep -n GUFO_BIN sweep.env` -> no key in sweep.env; shell env GUFO_BIN
  empty in the device session.
- Preflight stderr, verbatim:
  `PREFLIGHT FAIL: required sweep.env key GUFO_BIN is unset/empty`

### Check 3 — CAP_LIVE_LIMIT_PATH (O2): **PASSES today (P-2)**
- sweep.env: `CAP_GIB=80` (line 22), `CAP_RECHECK_REQUIRED=1` (line 25),
  `CAP_LIVE_LIMIT_PATH=/sys/kernel/debug/dri/0000:c4:00.0/amdgpu_gtt_mm`
  (line 34) — NOT empty as W16 SS2/O2 recorded at staging time.
- Only that one named file was read (no recursive /sys/kernel/debug scan):
  `sudo -n test -f <path>` -> exists YES; `sudo -n awk '$1=="size:" {print $2; exit}' <path>`
  -> `85899345920`, awk exit 0. sudo -n works non-interactively.
- Preflight stdout, verbatim:
  `preflight: live GTT cap verified: size=85899345920 bytes = 80 GiB == CAP_GIB`

### Check 4 — Fixtures manifest incomplete (W6/W7 state): **FAILS CLEANLY**
- `fixtures/` exists (created 2026-12-19 00:10) but is EMPTY: no
  manifest.tsv, no manifest.json, no gen_fixtures.py, no fixture files.
- Preflight stderr, verbatim:
  `PREFLIGHT FAIL: fixtures manifest missing: /home/volmarr/src/gufo-f16-bench/memory-campaign/mc9/fixtures/manifest.tsv (W6/W7 dependency)`
- Run-book SS2(e) standard (counted_tokens == target, no PENDING_COUNTER,
  sha256 recorded) is entirely unmet — nothing has been counted yet.

### Remaining preflight gates (all pass today, no FAIL lines emitted)
- sweep.env present; HOST/PORT/GGUF set; GGUF file exists:
  /mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf, 59402710752 bytes.
- Uptime gate: /proc/uptime = 1848 s >= MIN_UPTIME_S 1800 — passes with
  only ~48 s of margin (noted for arm time; a reboot re-arms this gate).
- MemAvailable gate: 113.75 GiB > MIN_MEMAVAILABLE_GIB 100 — passes.
- python3 and flock present (no FAIL lines; flock exercised in probes).

## Execution records

### --dry-plan
- Command: `cd mc9 && ./m5-sweep.sh --dry-plan` -> **exit 0**.
- Output shows `gufo_bin=<UNSET: sweep.env GUFO_BIN>`, sampler resolved
  (P-1), depths 32768 131072 262144 524288, cap_gib=80. It prints the
  plan and executes nothing — and, per D1, it does not gate anything.
- `bash -n m5-sweep.sh` -> OK.

### Isolated preflight (the harness's own preflight())
- Command: extract m5-sweep.sh lines 1..534 (everything before
  `main "$@"`) to /tmp/w14-preflight-only.sh, append
  `preflight; echo "PREFLIGHT_EXIT=$?"`, run with
  SWEEP_ENV=<mc9>/sweep.env FIXTURES_DIR=<mc9>/fixtures.
- Result: **PREFLIGHT_EXIT=1**. Stdout: the CAP-verified line (check 3).
  Stderr: exactly the two FAIL lines quoted in checks 2 and 4. No other
  output. Clean, named, non-zero — the required failure shape.

## Side-effect verification (before/after both executions)
- runs/ directory: absent before, absent after (`ls -ld runs` -> No such
  file or directory, both times). mc9 dir listing unchanged.
- Processes: `pgrep -af 'gufo serve|evict-sampler|m5-sweep'` matched only
  the probe's own shell command line — no serve, sampler, or sweep
  process was started by any W14 action.
- Flock: preflight() never touches the flock (acquisition is in main(),
  after preflight passes), so no W14 run could leave it held. The lock
  file /home/volmarr/src/.gufo-sr-gpu.lock pre-exists (0 bytes, mtime
  00:15, created by others). Probes during this session showed it
  intermittently held by OTHER crews' processes (one probe FREE;
  later probes HELD, with a neighbour `cargo build` process, pid 60138,
  observed with the lock in its fd table) — neighbour activity on a busy
  box, not a W14 side effect. At arm time the operator must confirm the
  flock is free (checklist step 0).
- Resident supervisor: pid 1873 before and after, untouched.

## Conclusion

The harness fails cleanly today — non-zero exit, two clearly named
reasons, zero side effects — for the two dependencies that are genuinely
missing (GUFO_BIN/O1, fixtures/W6-W7). Two tasking premises (sampler not
landed, CAP path empty) are stale: those gates pass because the
dependencies actually landed during this staging window, with one banking
caveat (sampler branch not yet on the fork). Defect D1 (no preflight-only
mode; --dry-plan exits 0 without gating) should be fixed before arm time.
When GUFO_BIN is named and the fixtures manifest lands, preflight as
written will pass end-to-end — arm only via W14_WIRING_CHECKLIST.md.
