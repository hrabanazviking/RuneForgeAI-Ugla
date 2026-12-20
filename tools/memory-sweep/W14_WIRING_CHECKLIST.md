# W14 — M5 Arm-Time Wiring Checklist (MC9, Ugla Memory Campaign)

The ordered list the operator executes when M1–M4 have landed and M5 is
to be armed. Work through it top to bottom; do not skip a step, and do
not invoke the sweep until step 7 completes. State verified by W14 on
2026-12-19 (see W14_PREFLIGHT_VERIFICATION.md): preflight currently
fails on GUFO_BIN (O1) and the fixtures manifest (W6/W7) only; the
sampler is on disk and the CAP live path is already named.

## Step 0 — Preconditions
- [ ] Coordinator confirms M1–M4 landed and M5 is authorised to arm.
- [ ] Box state re-checked (values move): uptime >= 1800 s
      (`awk '{printf "%d", $1}' /proc/uptime`; W14 measured 1848 s — a
      ~48 s margin, so re-check after any reboot) and MemAvailable
      > 100 GiB (`/proc/meminfo`).
- [ ] GPU flock free: `flock -n /home/volmarr/src/.gufo-sr-gpu.lock -c true`
      exits 0. If held, identify the holder and wait — never break the
      lock, never touch the resident supervisor.
- [ ] No other `gufo serve` / sampler process running.

## Step 1 — EVICT_SAMPLER: confirm banking, resolve, smoke (W2)
- [ ] Confirm MC1's branch is actually banked on the fork (W14 found it
      local-only): `git -C ~/src/gufo-m1-evict ls-remote fork refs/heads/yrsa/m1-evict-sampler`
      returns a sha matching the worktree HEAD (98117b85 at W14's check,
      or its reviewed successor).
- [ ] Resolve the sampler to MC1's banked path: set in sweep.env
      `EVICT_SAMPLER=/home/volmarr/src/gufo-m1-evict/tools/cache/evict-sampler.sh`
      (explicit set preferred over relying on the EVICT_SAMPLER_BANKED_PATH
      fallback), and `test -x` it.
- [ ] Smoke it per W2 SS1/SS2 (standalone, no engine):
      `sudo <sampler> -o /tmp/m5-arm-smoke.csv > /tmp/m5-arm-smoke.stdout.log 2>&1 &`,
      wait ~10 s of idle capture, then `kill -INT` the sudo PID (this
      doubles as the step 5 signal-forwarding test).
- [ ] Verify the smoke: stdout log contains `# evict-sampler start`
      BEFORE any data and `# evict-sampler stop` after the INT; the CSV
      has ~10 data rows at 1 Hz; the CSV header matches the W2 SS3 spec
      column set EXACTLY, in order (32 columns, `ts` first;
      `gpu_busy_pct` and `gpu_busy_percent` are distinct columns — do
      not merge). Consumers select columns by header NAME, never by
      position (W2 SS3). `unavailable` cells are acceptable per W2 SS4;
      a header-only CSV or a missing start marker is not.

## Step 2 — GUFO_BIN: name the integrated-main build (O1)
- [ ] Add `GUFO_BIN=<absolute path to the integrated-main gufo build>`
      to sweep.env (the key does not exist yet; W16/run book own the
      exact path once the M-phase integration build lands).
- [ ] `test -x "$GUFO_BIN"` passes; record the binary's build identity
      (path + any version/commit output) for the run manifest trail.
- [ ] Confirm the GGUF still resolves: sweep.env GGUF_PATH =
      /mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf exists.

## Step 3 — CAP_LIVE_LIMIT_PATH: re-confirm the live cap (O2)
- [ ] Already named in sweep.env (line 34):
      `/sys/kernel/debug/dri/0000:c4:00.0/amdgpu_gtt_mm`. Re-confirm at
      arm time — read ONLY this one named file (NEVER a recursive grep
      over /sys/kernel/debug; it hangs):
      `sudo -n awk '$1=="size:" {print $2; exit}' /sys/kernel/debug/dri/0000:c4:00.0/amdgpu_gtt_mm`
- [ ] The value must equal CAP_GIB x 2^30 (at CAP_GIB=80:
      85899345920). If the machine limit changed, CAP_GIB and the live
      value must be reconciled by the coordinator BEFORE arming —
      preflight aborts on any mismatch by design (W16 CAP re-read rule).

## Step 4 — Fixtures: manifest complete and counted (W6/W7, run book SS2(e))
- [ ] fixtures/ contains gen_fixtures.py, manifest.json, and
      manifest.tsv, and the two manifest forms agree. manifest.tsv is
      tab-separated with header row, columns name,tokens,path,sha256,
      with rows for 32k, 128k, 262k, 500k plus the `short` row the
      DOWN/IDLE legs consume.
- [ ] Every fixture's counted_tokens == its target, counted with the
      house counter (GGUF-embedded Qwen4 tokenizer via reference_probe
      --tokenize-only; llama-tokenize CANNOT count this model — W4
      SS1.3). NO fixture may carry a placeholder / PENDING_COUNTER
      count: grep the manifests for PENDING_COUNTER and get zero hits.
- [ ] Each written fixture file was re-encoded and asserted == target
      before hashing; sha256 recorded in the manifest (the harness
      verifies sha256 per depth before use).
- [ ] server_verified_tokens starts null in manifest.json; it is filled
      by the runner from usage.prompt_tokens on first use (run book
      SS2(e)) — a fixture is accepted only when counted == server ==
      target.

## Step 5 — Sudo signal forwarding for the sampler child (O7)
- [ ] `sudo -n true` succeeds for the harness user (non-interactive
      sudo at arm time; W2 spec runs the sampler under sudo).
- [ ] Using the step 1 smoke: the `kill -INT` was delivered to the SUDO
      PID, and the sampler child actually exited with the
      `# evict-sampler stop` marker appearing within
      SAMPLER_MARKER_TIMEOUT_S (10 s). If the marker does not appear,
      sudo is not forwarding the signal — DO NOT ARM; the harness would
      flag sampler_stop=unconfirmed on every depth. Fix the sudo/
      invocation arrangement first and repeat the smoke.

## Step 6 — Preflight-only pass, then --dry-plan full pass
- [ ] KNOWN GAP (W14 defect D1): the harness has no preflight-only
      mode — `--dry-plan` prints the plan and exits 0 WITHOUT running
      the gates. Preferred: land a `--preflight` subcommand first.
      Until then, use W14's isolated method (extract m5-sweep.sh up to
      the `main "$@"` line into /tmp, append a `preflight` call, run
      with SWEEP_ENV/FIXTURES_DIR set to the real paths) and require
      exit 0 with the stdout line
      `preflight: live GTT cap verified: size=85899345920 bytes = 80 GiB == CAP_GIB`
      (value per step 3) and NO `PREFLIGHT FAIL` lines.
- [ ] Then `./m5-sweep.sh --dry-plan` and review the printed plan line
      by line: gufo_bin resolved (no UNSET), sampler = the step 1 path,
      fixtures_manifest = the step 4 manifest, contexts = depth+8192,
      --enable-yarn ONLY for 524288, lock file =
      /home/volmarr/src/.gufo-sr-gpu.lock, and confirm it created no
      runs/ directory.
- [ ] Coordinator item before arming (W8 O3): RESTORE_RATE_MAX_PER_S
      is currently the harness default 10x THRASH_PER_S (500/s), not a
      ratified gate — MC8/W16 ratify it or set it explicitly in
      sweep.env.

## Step 7 — Hand over to the run book
- [ ] All boxes above ticked. From here the M5_RUN_BOOK.md takes over:
      its SS2 pre-run verifications (including the YaRN pre-flight leg
      for the 500k depth — serve-path YaRN is unverified, W8) and its
      run procedure govern. The sweep is invoked only as the run book
      directs.
