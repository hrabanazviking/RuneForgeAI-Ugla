# M5 RUN BOOK — Acceptance Sweep (Ugla Memory Campaign)

**Crew / slice:** MC9 (M5 acceptance-sweep staging), worker W15 — the run book.
**Status: STAGING — DOCUMENTATION ONLY.** This book was written from documents
read on 2026-12-19 (~00:05 EST). No engine run, no build, no sampler run, no
GPU work was performed to produce it, and this book authorises no run by
itself: M5 fires only when every precondition in §2 is verified green, in
order, on the day. Purpleraider only. Household Laws apply to every step.

**Staging dir (all paths below are relative to it unless absolute):**
`~/src/gufo-f16-bench/memory-campaign/mc9/` on purpleraider (homelink-775910).

---

## 1. PURPOSE + DONE-MEANS

### 1.1 Purpose

To execute, once, the M5 acceptance sweep of the Ugla Memory Campaign —
Vince's ladder test at 32k / 128k / 262k / 500k context under the M1 sampler —
against the integrated engine (M1–M4 banked and integrated by MC10), and to
produce a checker verdict (`verdict.json` + `verdict.md`) that either
discharges M5 or leaves it open with named reasons. The sweep is a ladder
test, not a crash hunt (Vince §2.6).

### 1.2 The exact Done-means this sweep discharges

Campaign plan (`files/UGLA_MEMORY_CAMPAIGN_PLAN.md`), slice M5, verbatim in
substance:

> **M5 — Acceptance sweep.** Vince's ladder test: 32k / 128k / 262k / 500k
> under the sampler. Must show flat restore rate at the low end, non-linear
> rise at 262k, SHED_1/SHED_2 entry AND exit on the way down, restore rate
> back to baseline after trim.

Campaign plan, "Done means", verbatim:

> M1–M5 banked and the acceptance sweep passed at the stepped GPU limit,
> with the sampler + ladder live in the engine. Then Yrsa reports to
> Volmarr and the halt on other Ugla work lifts only on his word.

So this sweep discharges M5 **only** if the checker verdict is PASS (W5 spec
§10 aggregation: PASS iff criteria (c) flat, (d) non-linear rise, (e) shed
entry/exit, (f) post-trim return are all PASS; any FAIL ⇒ FAIL; otherwise
INCONCLUSIVE — and INCONCLUSIVE is not a soft pass: M5 stays open with the
inconclusive reason(s) as the next work item). A PASS here does not by itself
lift the halt on other Ugla work — see §8.

### 1.3 Framing — Vince's ratchet line

Vince §2.6, verbatim, is the framing for the whole sweep:

> "A ladder that cannot come back down is a ratchet, and a ratchet is a
> slow crash."

The campaign plan (M5) carries the same line: "A ladder that cannot come
back down is a ratchet, and a ratchet is a slow crash — the campaign is not
done until the way down is proven." Every exit criterion in the checker
(W5 §6.3, E1–E4) exists to enforce this: an exit counts only if usage fell
through the exit threshold **while the run continued** — never because the
run or the process ended.

---

## 2. PRECONDITIONS — each verified, with command + expected evidence

Run these in order. Any precondition that cannot be verified is a STOP for
the affected leg (see the per-item disposition); do not improvise around one.
All git verification is on purpleraider, repo `~/src/gufo-dev`, remote `fork`
(MC10 ledger rule: shas from reports alone are never entered as verified;
MC10 verifies via `git ls-remote`).

### 2(a) M1–M4 banked AND integrated by MC10; fork main hash recorded + ls-remote-verified

- Command (on purpleraider):
  `git -C ~/src/gufo-dev ls-remote fork refs/heads/main`
  and read MC10's integration ledger section in
  `hidden_files/UGLA_MEMORY_SWARM_STATE.md` (goal hidden_files, VM copy) /
  the MC10 ledger on the box.
- Expected evidence: the ls-remote hash for fork main is recorded in this
  book's run-day addendum AND in the sweep run manifest; MC10's ledger shows
  M1, M2, M3, M4 each banked and integrated (M4 as ONE integration, sub-order
  MC4 → MC5 → MC6, per MC10/MC6 liaison in the swarm state). The harness and
  checker run against that integrated main checkout only (W3 §4 item 4:
  "All three checks re-verified against the integrated main before the first
  sweep run (per MC10 ledger: M5 fires last, on integrated main only)").
- If not: STOP. M5 does not fire on worktree code, branch code, or a
  report-claimed hash.

### 2(b) MC8 ratifications R1–R9 dispositioned — esp. R2 (restore-rate counter source)

Source: W5 spec §9 (R1–R9) + §8 parameter table. The checker refuses a clean
verdict from unratified defaults: unless the config sets `PARAMS_RATIFIED=1`,
every checker output is labelled `UNRATIFIED_PARAMETERS` (checker/__main__.py
header; W5 §8). At this book's writing, `PARAMS_RATIFIED` is **absent from
sweep.env** (grep, 2026-12-19) — PENDING, owner MC8 / MC9 coordinator.

- Verification: read MC8's ratification record (swarm state, MC8 section, as
  recorded by the MC9 coordinator) and confirm each of R1–R9 is dispositioned
  (ratified as proposed, or amended with the amendment text recorded). R8
  requires each §8 default dispositioned — silence on a parameter is not
  ratification (W5 §9 R8).
- **R2 — the restore-rate counter source must be NAMED.** W5 §2.1 fixes the
  primary metric as the sampler column `kfd_svm_range_restore_work_per_s`.
  MC1-W2 recon (kernel `7.3.0-15-generic` on purpleraider) found **none** of
  the ten specced KFD/SVM/evict/restore counters present — no counter file in
  debugfs/sysfs, no `kfd`/`svm`/`amdkfd` tracepoints in the 2,545-event
  `available_events` list; SVM compiled in (`CONFIG_HSA_AMD_SVM=y`) but
  exporting no counters (W5 §0, citing `hidden_files/m1/W2_kfd_svm_counters.md`).
- Disposition rule (binding, W5 §3.3 + §9 R2): MC8 must state, **before the
  runs**, which kernel/source the primary counter will actually come from on
  the run kernel (in-tree counter, tracepoint, BPF, or a different kernel),
  OR ratify that M5 runs knowing §3.3 returns INCONCLUSIVE on the primary.
  Naming a substitute after seeing run data is forbidden; substituting the
  cross-check (`kfd_svm_restore_calls_per_s`), `restore_count_per_s`, a
  vmstat proxy, or occupancy for the primary is forbidden (W5 §3.3).
- **Does the sweep run at all if the primary stays unavailable? YES — run it.**
  Run for the usage/ladder evidence (criteria (e) shed entry/exit is judged
  on `mem_info_gtt_used / T` + rung-transition logs, W5 §6) and for whatever
  sampler columns do exist; **expect INCONCLUSIVE on the restore-rate
  criteria** — (c) flat, (d) non-linear rise, (f) post-trim return all need
  the primary (W5 §§4–5, 7) and evaluate INCONCLUSIVE (reason
  `PRIMARY_UNAVAILABLE`) when it is unavailable for every sample of a run.
  The sweep verdict is then INCONCLUSIVE overall (W5 §10), M5 stays open,
  and the named next work item is the R2 counter source — never a verdict
  manufactured by substitution.
- Also dispositioned under this item: R9 needs MC4's confirmation (not only
  MC8's) that `mem_info_gtt_used / T` is the usage Vince §2.2 governs
  (W5 §9 R9). Without R9 + MC4 confirmation, checker work on §6 waits.

### 2(c) MC4 rung-token spelling ratified — OR tracker dual-spelling mode confirmed

- The contracted transition line is
  `event=pressure_rung from=<RUNG> to=<RUNG> used_frac=<float> psi_some=<float>`
  (W3 §2.1, MC4-CONTRACTED / MISSING in the current tree; swarm-state MC4
  interface contract). The open spelling question is the rung tokens:
  `NORMAL/WATCH/SHED_1/SHED_2` vs enum `kNormal/kWatch/kShed1/kShed2`
  (W3 §4 item 1, owner MC4; MC6 liaison in the swarm state records the rung
  enum spelling as `kNormal/kWatch/kShed1/kShed2`).
- Verification (either road satisfies this precondition):
  1. MC4's ratified spelling is recorded in the swarm state / W3 contract, AND
     the integrated engine emits that spelling; or
  2. Dual-spelling mode is confirmed in the tracker actually used:
     `checker/rung_tracker.py` accepts BOTH spellings and normalises
     internally to `NORMAL/WATCH/SHED_1/SHED_2` (W9_TRACKER_NOTES.md:
     "The tracker accepts BOTH spellings, normalises internally…";
     rung_tracker.py alias table maps `kNormal/kWatch/kShed1/kShed2`).
     Confirm on the day by reading the alias table in the banked tracker and
     by the tracker's synthetic self-check outputs under `checker/selfcheck/`.
- If neither: §6 of the checker is INCONCLUSIVE (reason `NO_TRANSITION_LOG`)
  by construction (W5 §6.1) — record that expectation before running; do not
  let the checker pattern-guess a format (W5 §6.1).

### 2(d) MC6 shed / trim / dtype log formats ratified — else those sub-checks are INCONCLUSIVE (no log source)

- W3 §§2.3–2.5: the KV shed-step line, the context-trim line, and the
  admission-dtype field are all **MC6-EXPECTED / MISSING**, formats
  unratified. W3's proposed templates (NOT ratified, do not treat as fact):
  shed `[PROPOSED] event=kv_shed step=<n> freed_bytes=<bytes> session=<id> oldest_first=1 system_prompt_pinned=1 rung=<RUNG>`;
  trim `[PROPOSED] event=context_trim session=<id> tokens_before=<n> tokens_after=<n> checkpoint=<id|none> rung=<RUNG>`;
  dtype `[PROPOSED] event=admitted … kv_dtype=<fp16|q8_0|q4_0> used_frac=<float> rung=<RUNG>`.
- Verification: MC6 has posted and ratified the three formats (or
  counter-proposals) and they are recorded before the run; the run manifest's
  `trim_log_pattern` is recorded **before** the run (W5 §1 — the spec
  deliberately supplies no default; absence ⇒ §7 INCONCLUSIVE).
- If unratified at run time: **those sub-checks are INCONCLUSIVE (no log
  source)** — W3 §4 item 2, verbatim in substance: "until then those three
  sweep checks are `indeterminate (no log source)`." Concretely: no logged
  trim ⇒ criterion (f) cannot be evidenced as designed (W5 §7 step 1: no
  matching trim line ⇒ FAIL reason `NO_TRIM_LOGGED` once a ratified pattern
  exists; with no pattern recorded pre-run, §7 is INCONCLUSIVE per W5 §1);
  shed/dtype observations are reported as unobserved, never inferred.
  Parser exclusions that hold regardless (W3 §§2.3–2.4):
  `event=ram_cache_trimmed` is a startup RAM-cache trim and is NEVER a
  context trim; `event=state_lending sheds=…` is NOT a KV shed step.
- MC5 item riding here (W3 §4 item 3): MC5 confirms no log line will exist
  for pass-width/micro-batch caps and admission_hold, so the sweep claims
  them only by inference from §2.1 transitions — or contracts lines for them.

### 2(e) Fixtures manifest complete with counted tokens (no PENDING_COUNTER) + server_verified_tokens plan

- Required layout (W4 §3.4): `fixtures/` in this dir with `gen_fixtures.py`
  and `manifest.json`; the harness consumes `fixtures/manifest.tsv`
  (columns `name, tokens, path, sha256`, header row; m5-sweep.sh
  `fixture_by_label`). Both manifest forms must agree.
- Each fixture entry carries `counted_tokens` from the house counter — the
  GGUF-embedded Qwen4 tokenizer via the reference probe (W4 §1.5:
  `reference_probe --model /mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf --tokenize-only …`,
  parsing `prompt tokens (N):`). llama-tokenize CANNOT count this model
  (W4 §1.3, proven: the installed llama.cpp build does not know the `qwen4`
  pre-tokenizer), and the old soak files are Ministral-3-nominal, not
  Qwen4-exact (W4 §§1.4, 2.1, 2.4). **No fixture may carry a placeholder /
  PENDING_COUNTER count**: `counted_tokens` must equal the target
  (32k label = manifest `context_tokens`, never label arithmetic — W5 §1:
  labels are names, not numbers), the written file re-encoded and asserted
  == target before hashing (W4 §3.2 step 3), and `sha256` recorded.
- `server_verified_tokens` plan (W4 §3.4): the field starts `null` and is
  filled by the M5 runner from the raw `/v1/completions` (harness judged path, MC9-R F1 fix: raw completions only) `usage.prompt_tokens` on first use; a
  fixture is *accepted* only when counted == server_verified == target.
  The harness records `usage.prompt_tokens` per leg into the response JSON
  (m5-sweep.sh UP phase). A counted-vs-server mismatch is recorded verbatim
  in the run manifest and that depth's evidence is flagged — never silently
  re-labelled.
- **State at this book's writing: PENDING — the `fixtures/` directory does
  not exist in the mc9 dir** (verified by listing, 2026-12-19). Owner:
  W6/W7 (harness preflight names it "W6/W7 dependency":
  `PREFLIGHT FAIL: fixtures manifest missing … (W6/W7 dependency)`).

### 2(f) Sampler present at its banked path (preflight fails otherwise)

- Banked path (W2 §0): repo-relative `tools/cache/evict-sampler.sh`;
  absolute banked path `/home/volmarr/src/gufo-m1-evict/tools/cache/evict-sampler.sh`,
  branch `yrsa/m1-evict-sampler`, proof CSVs under
  `~/src/gufo-f16-bench/m1-evict-sampler/`. Resolution order (W2 §1;
  m5-sweep.sh `resolve_sampler`): `$EVICT_SAMPLER` env → banked path →
  integrated-main `~/src/gufo-dev/tools/cache/evict-sampler.sh`.
  `sweep.env`: `EVICT_SAMPLER=` (empty, run-time-resolved),
  `EVICT_SAMPLER_BANKED_PATH=/home/volmarr/src/gufo-m1-evict/tools/cache/evict-sampler.sh`,
  `SAMPLER_PREFLIGHT_MUST_EXIST=1`, `SAMPLER_INTERVAL_S=1`.
- Verification: `test -x /home/volmarr/src/gufo-m1-evict/tools/cache/evict-sampler.sh`
  (or the resolved path) succeeds, AND MC1/MC10 banking evidence for the
  sampler exists (branch banked; a sampler CSV from a real 262k run is M1's
  proof per the campaign plan, slice M1). Harness behaviour if absent:
  `PREFLIGHT FAIL: evict-sampler unresolved (W2 SS0/SS1: MC1 script not banked yet)`
  and the sweep does not start (m5-sweep.sh preflight).
- State at this book's writing: a file `evict-sampler.sh` **exists** in
  `~/src/gufo-m1-evict/tools/cache/` (listing, 2026-12-19) — presence on disk
  noted; its banked/integrated status is MC1/MC10's to confirm under §2(a).
  W2's earlier recon (2026-12-18 ~23:55 EST) found it NOT landed and
  `git ls-remote fork refs/heads/yrsa/m1-evict-sampler` empty; treat the
  discrepancy as "verify banking on the day", not as settled.

---

## 3. PRE-FLIGHT VERIFICATION LEG — retires yarn_serve=unverified (gate-checked, flock-held)

Why this leg exists: no serve-path run of the Qwen4-35B-A3B Heretic model
exists anywhere on disk; every Qwen4 long-context measurement on record is
engine-direct ctest, and whether `gufo serve llm` works for Qwen4 at sweep
depths — and whether it needs `--enable-yarn` above native — is UNVERIFIED
(W1 §5c). The serve flag itself exists: serve.cpp offers
`-c, --context N` and `--enable-yarn` — "YaRN for --context above the native
262144" (W1 §5b). The harness therefore launches the 524288 depth with
`--enable-yarn` and records `yarn_serve=unverified` in its manifest
(m5-sweep.sh header). This leg retires that flag before the full sweep
trusts the 500k depth.

Procedure (a real, small run — the only run this book schedules before the
sweep proper):

1. Pass the §4 crash gates first (uptime, calm load, MemAvailable, flock).
   Acquire the GPU flock `~/src/.gufo-sr-gpu.lock` (sweep.env `FLOCK_PATH`)
   and hold it for the whole leg.
2. Serve the Heretic artifact at the 500k configuration exactly as the
   harness will: `GUFO_KV_CACHE_TYPE=f16` (sweep.env `KV_CACHE_TYPE`),
   `gufo serve llm --host $HOST --port $PORT --model /mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf --served-model-name $SERVED_MODEL_NAME --context 524288 --enable-yarn --log-level debug`
   (host/port/model/name from sweep.env — no hardcoded addresses,
   Household Law 7; `--context 524288` is the depth named for this leg;
   note sweep.env's per-depth serve context is `CONTEXT_524288=532480`
   = depth + 8192 margin per W16/W1 pattern — the leg uses the harness's
   own values from sweep.env, not hand-typed ones, so the leg proves the
   exact configuration the sweep will run).
3. Wait for readiness the proven way (W1 §5a soak pattern): the
   `event=listening` anchor in the engine log (W3 contract; harness waits
   for it, timeout `READY_TIMEOUT_S=600` in the harness defaults).
4. POST one short prompt (the short fixture / a brief prompt file) to
   `/v1/completions`, temperature 0, small `max_tokens`.
5. **Success = all three:** the server answers (HTTP 200 with a completion),
   `usage.prompt_tokens` in the response is sane (a positive integer
   consistent with the short prompt actually sent — not 0, not the full
   context size, not unparsed), and no crash (serve process alive after the
   response; engine log carries no shutdown/crash line). Record the
   response JSON, the serve log, and the observed `usage.prompt_tokens`
   into the pre-flight record in the run dir; the `yarn_serve=unverified`
   flag is then retired for this sweep and the retirement is noted in the
   sweep manifest and in the report to the coordinator (§8).
6. **If it fails:** the 500k leg is **BLOCKED**. Record the failure verbatim
   (serve log tail, client error, exit state — copied, not paraphrased)
   into the run dir and the sweep manifest. Run the sweep at
   32k / 128k / 262k only (depths at/below native 262144, no YaRN needed:
   sweep.env `YARN_32768=0, YARN_131072=0, YARN_262144=0`). Because the
   waydown run is expected to be the 500k run (W5 §1: exactly one run has
   `waydown_run=true`, expected the 500k run), losing 500k caps the
   **verdict for the sweep as a whole at INCONCLUSIVE** — record
   `yarn_serve=unverified` / pre-flight failure as the reason; criteria
   (e)/(f) are then evaluated only if a waydown run is honestly available
   at a lower depth under the pre-run manifest, and never by re-labelling
   a lesser run after the fact. Release the flock; report up the chain (§8).

---

## 4. CRASH GATES — checklist (all must hold before load; re-checked at the sweep's own preflight)

Source: campaign plan ("No heavy runs until the box is up ≥30 min and calm",
Law 8), m5-sweep.sh preflight, sweep.env (W16).

- [ ] **Uptime ≥ 30 min:** `awk '{printf "%d", $1}' /proc/uptime` ≥
      `MIN_UPTIME_S=1800` (sweep.env). Harness: `PREFLIGHT FAIL: uptime …`
      otherwise. No massive tests on a just-booted box (Household Law 8).
- [ ] **Calm load:** load average consistent with an idle box (operator
      reads `uptime` / `/proc/loadavg` at gate time and records it in the
      run manifest; no other heavy run in flight — the flock check below
      is the enforcement).
- [ ] **MemAvailable > 100 GiB:** `awk '/^MemAvailable:/{print $2}' /proc/meminfo`
      must exceed `MIN_MEMAVAILABLE_GIB=100` GiB (sweep.env; harness
      preflight compares in kB and fails at ≤ the floor).
- [ ] **Flock held for the whole sweep:** one flock on
      `/home/volmarr/src/.gufo-sr-gpu.lock` (sweep.env `FLOCK_PATH`),
      acquired non-blocking before the first depth and released only at
      sweep end (m5-sweep.sh main: fd 9, `flock -n 9`; failure =
      `PREFLIGHT FAIL: cannot acquire … (another GPU run holds it)`).
      One heavy run at a time (campaign plan, Rules).
- [ ] **GPU limit read live and matched against sweep.env CAP_GIB:**
      `CAP_GIB=80` in sweep.env is CONFIG — Volmarr's stepped limit
      (90 → 80 GiB step-down, campaign plan "First motion"; expected
      `mem_info_gtt_total = 85,899,345,920 B`) — not a measurement
      (W16_CONFIG_NOTES §2). At run time the harness MUST re-read the
      limit from the live machine and MUST abort before load on mismatch
      (sweep.env `CAP_RECHECK_REQUIRED=1`). Live read on the day:
      read `mem_info_gtt_total` from the AMDGPU sysfs mem_info file for
      the render card (the same source the sampler's
      `mem_info_gtt_total` column reports, Vince §1) and compare against
      85,899,345,920 B / CAP_GIB=80.
      **OPEN ITEM, stated honestly (W16 §2):** no source document names
      the exact file/mechanism carrying the live machine limit, and
      sweep.env's `CAP_LIVE_LIMIT_PATH=` is **empty** at this writing;
      the harness preflight therefore FAILS closed
      (`PREFLIGHT FAIL: CAP_RECHECK_REQUIRED=1 but CAP_LIVE_LIMIT_PATH is empty … must not run against a stale configured cap`).
      Naming that path (or ratifying the sysfs read above as the live
      source) is a run-day precondition owned by W16/MC9 coordinator —
      **mismatch or unnamed source = abort before load**, never run on
      the configured number alone.
- [ ] **Config complete:** `python3 check_config.py sweep.env` exits 0
      (W16 checker: fails on missing/duplicate keys, derives T/S and
      prints the threshold table). At CAP=80: R = 9.6 GiB,
      T = 70.4 GiB = 75,591,424,409.6 B, S = 76.8 GiB (W16 §1, exact
      fractions — compare in fractions of T, never against rounded byte
      constants copied from a table). NOTE at this writing: the harness
      preflight additionally requires a `GUFO_BIN` key (m5-sweep.sh
      preflight loop over HOST PORT GGUF GUFO_BIN); `GUFO_BIN` is
      **absent from sweep.env** as staged (grep, 2026-12-19) — PENDING,
      owner W16. Until it is set, preflight fails closed, correctly.
- [ ] **Sampler + fixtures + binary present:** §2(e) and §2(f) verified;
      harness preflight checks sampler resolution, fixtures manifest
      presence, every fixture sha256 against manifest.tsv, GGUF file
      present (`GGUF_PATH=/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf`),
      python3 and flock available.

---

## 5. STEP-BY-STEP — harness, phases, outputs, checker, verdict files

### 5.1 Invocation

```
cd ~/src/gufo-f16-bench/memory-campaign/mc9
./m5-sweep.sh --dry-plan   # staging aid: prints the full step plan, executes NOTHING; not a run, not proof
./m5-sweep.sh              # the sweep — only when M5 is armed (all §2 + §4 green, §3 leg done or dispositioned)
```

Config comes only from `sweep.env` in this dir (harness sources it;
missing required keys are a hard preflight failure). Run identity:
`RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)`, outputs under `runs/<run-id>/`
(m5-sweep.sh). Depths (serve `--context` per sweep.env): 32768 →
`CONTEXT_32768=40960` (W1-proven), 131072 → 139264, 262144 → 270336,
524288 → 532480 (depth + 8192 pattern, W16); YaRN only at 524288
(`YARN_524288=1`). Labels: `FIXTURE_LABELS=32k,128k,262k,500k` matching
`DEPTHS=32768,131072,262144,524288`.

### 5.2 Phase order (per depth — ONE serve lifetime per depth, harness design)

1. **Preflight** (step 0): §4 gates inside the harness (env keys, uptime,
   MemAvailable, CAP re-read, sampler, fixtures + sha256, binary, GGUF).
2. **Flock:** acquire the single whole-sweep flock (§4).
3. **Per depth, in ascending order 32k → 128k → 262k → 500k:**
   a. Create the run manifest `manifest-<label>-<run-id>.txt` (config echo
      + `date -Ins` stamps; W3 contract).
   b. Launch serve (values from sweep.env; `--enable-yarn` iff
      `YARN_<depth>=1`; 500k manifest records `yarn_serve=unverified`
      unless §3 retired it); wait for `event=listening`
      (timeout 600 s).
   c. Start the sampler BEFORE any load: `sudo <sampler> -o sampler-<label>-<run-id>.csv`,
      poll for `# evict-sampler start` (timeout 10 s) (W2 contract:
      start marker before load, `kill -INT` stop, stop-marker discipline,
      one sampler instance per depth run, inside the flock).
   d. **UP:** POST the depth fixture to `/v1/completions` (raw; MC9-R F1)
      (temperature 0, seed 1234, `max_tokens=UP_GEN_TOKENS` default 512)
      → `response-<label>-up.json`; record `usage.prompt_tokens`
      (this is also the §2(e) server-verification capture); drift sample
      (MemAvailable + serve RSS into `drift.tsv`).
   e. **DOWN (the way down — while the process LIVES):** clients
      disconnect; descending smaller fixtures then the short fixture,
      `max_tokens=DOWN_GEN_TOKENS` (default 64), `DOWN_SETTLE_SECONDS`
      (default 45 s) settle + drift sample per step, same serve lifetime
      (W4 §3.3 down-ramp shape: `500k → short → 262k → short → 128k → short → 32k → short`
      within the waydown run's session sequence). This phase is what
      criteria (e)/(f) judge; a depth that only goes up proves nothing
      (§1.3).
   f. **IDLE:** `IDLE_SECONDS` (default 120 s) no load; drift sample; one
      short baseline probe (`max_tokens=IDLE_GEN_TOKENS` default 32).
   g. Tripwires checked at every phase boundary and during waits (§6).
   h. Stop sampler (`kill -INT`, wait for `# evict-sampler stop`;
      escalate INT→TERM and flag `sampler_stop=unconfirmed` if the marker
      never lands); shut down serve via TERM, wait for exit + the
      `# mc9-run stop` marker; close the manifest.
4. **Step Z:** release the flock; print the run dir. Cleanup on any exit
   kills ONLY this harness's own serve/sampler PIDs — never the resident
   supervisor, never any systemd service; no `pkill`/`killall`/`systemctl`
   anywhere in the harness (m5-sweep.sh design notes).

A failed/aborted depth is recorded in its own manifest and does NOT block
the remaining depths (harness main loop; Household Law 3) — but see §6:
recorded-as-aborted evidence is partial evidence, never a pass.

### 5.3 Where outputs land (per sweep: `runs/<run-id>/`)

Per depth: `manifest-<label>-<run-id>.txt`, `engine-<label>-<run-id>.log`
(merged stdout/stderr serve log, `--log-level debug` per W3),
`sampler-<label>-<run-id>.csv`, `sampler-<label>-<run-id>.stdout.log`,
`response-<label>-up.json` (+ down/idle response JSONs), `drift.tsv`.
Raw evidence is never edited, filtered, or rewritten in place (W3 §3 raw
evidence rule; W2 §5 for the CSV) — analysis works on copies.
Checker side-outputs per run dir: `timeline.tsv` + `timeline.json`
(rung tracker, §5.4).

### 5.4 Checker invocation

After the sweep completes (or aborts — §6), from this dir:

```
python3 checker/rung_tracker.py <run-dir>            # per run dir: timeline.tsv/json (evidence only, no verdicts — W9)
python3 -m checker <sweep-run-dir> [--config sweep.env] [--out-dir DIR]
# equivalently: python3 checker/__main__.py <sweep-run-dir> [--config sweep.env]
```

The checker loads every run dir under the sweep run dir (`series.load_sweep`),
runs the registered criterion modules (`crit_flat_rise.py` — criteria
(c)/(d); `crit_shed_return.py` — criteria (e)/(f); if the shed/return module
were absent its criteria report NOT_EVALUATED, never PASS — checker/__main__.py),
and aggregates per W5 §10. It echoes the full ratified parameter set used;
without `PARAMS_RATIFIED=1` in the config, outputs are labelled
`UNRATIFIED_PARAMETERS` throughout (W5 §8) and the verdict is read as
provisional on that ground alone. `checker/report.py` renders the verdict
files (§5.5) from the criterion results — it contains no threshold logic
and recomputes nothing (W12 notes).

Self-check before trusting a checker run: the synthetic fixtures under
`checker/selfcheck/` (case_pass / case_drift128 / case_unavailable /
case1_genuine_exit / case2_exit_by_termination / case3_no_trim_lines,
all labelled tool-validation only, not ladder evidence) must reproduce
their `expected.json` verdicts via `checker/selfcheck/run_selfcheck.py`.

### 5.5 Verdict files

`verdict.json` (schema `mc9.verdict/1`) + `verdict.md`, written by default
into the sweep run dir (W12: verdict.json carries per-criterion verdicts
with every deciding number and its source, the config snapshot, run
manifests and timelines verbatim, aggregated flags, the aggregation rule,
and a `what_would_change` list; verdict.md leads with the headline overall
verdict, then the criterion table, config snapshot, evidence paragraphs,
and "What would change this verdict"). Per W5 §10, every checker report
must also include, per run: the ratified parameter table used, baseline
`B` (or why undefined), `L32/L128/L262/L_pred(262)`, coverage and gap
statistics per judged segment, all counted AND rejected entries/exits
with rejection reasons, the trim instant and post-trim window statistics,
and all flags raised (`CROSSCHECK_MISSING`, `CROSSCHECK_DIVERGENT`,
`THRASH_BINDING_UNRATIFIED`, `BELOW_BASELINE`, `UNRATIFIED_PARAMETERS`).

---

## 6. ABORT criteria + procedure

### 6.1 Tripwires (harness-enforced, checked at every phase boundary and during waits — m5-sweep.sh tripwire_check)

- **Engine process lost:** serve PID no longer alive ⇒
  `ABORT_REASON=engine_process_lost` (also `engine_died_before_listening`,
  `listening_timeout_s=600`).
- **MemAvailable below floor:** MemAvailable < `ABORT_MEM_FLOOR_GIB=30` GiB
  (sweep.env; harness alias MEM_FLOOR_GIB) ⇒
  `memavailable_below_floor`. (Distinct from the §4 entry gate of >100 GiB:
  100 GiB to start, 30 GiB floor to continue.)
- **Extreme restore rate:** last complete sampler CSV row's
  `restore_count_per_s` (selected by header name, W2 §3) above
  `RESTORE_RATE_MAX_PER_S` ⇒ `restore_rate_extreme`. At staging values
  this is the harness default 10 × THRASH_PER_S = 500/s, labelled
  `harness_default_10x_thrash` in every manifest — a harness safety
  tripwire, never a spec gate, and distinct from the ladder's THRASH
  trigger (50/s for 5 s ⇒ at least SHED_1, Vince §2.2). If the primary
  restore columns are `unavailable`, this tripwire has no input — record
  that; do not substitute another column (§2(b)).
- **Per-depth hard failures:** fixture missing from manifest, fixture
  file missing, fixture sha256 mismatch, sampler start marker missing
  (`sampler_start_marker_missing`), UP/DOWN/IDLE request failure — each
  aborts that depth with the reason recorded (m5-sweep.sh abort_run).
- **Preflight failures (§4)** abort before load: they are harness
  failures, not a sweep FAIL (W16 §2 wording for the CAP re-read).

### 6.2 Procedure on abort

1. The harness records in that depth's manifest: `status=aborted`,
   `abort_reason=<verbatim reason>`, `aborted_at=<date -Ins stamp>`
   (abort_run), and prints `ABORT depth-fixture=<label> reason=… (logs kept in <run dir>)`.
2. Cleanup kills ONLY the harness's own serve/sampler PIDs (TERM to
   serve; INT→TERM escalation for the sampler with the
   `sampler_stop=unconfirmed` flag if the stop marker never lands).
   Nothing else on the box is touched.
3. Remaining depths still run, each in a fresh serve lifetime (harness
   main loop) — an abort is data, not a stop order for the whole sweep,
   UNLESS §7 applies (the box itself is in trouble).
4. The flock is released only at sweep end (or process exit).

### 6.3 How a partial sweep is recorded

**Partial evidence is banked as partial, never rounded up.** Concretely:
completed depths keep their full evidence; aborted depths keep their
logs/CSVs/manifests exactly as they stood at abort (raw evidence rule,
§5.3); the checker runs over whatever run dirs exist and its aggregation
(W5 §10) yields FAIL or INCONCLUSIVE accordingly — a depth that never
ran contributes no PASS, the waydown criteria are judged only on a real
waydown run, and the verdict files state the abort reasons and the
`what_would_change` list (W12). The sweep report (§8) names the sweep
PARTIAL with the aborted depth(s) and reason(s) verbatim. Nobody edits a
manifest, CSV, or log after the fact to improve the picture.

---

## 7. IF THE BOX FALLS

Purpleraider has fallen before in exactly this territory: the campaign's
crash evidence is a kernel death in the amdgpu/KFD userptr/SVM restore
path after an hour of escalating stalls — not OOM, not heat, not
filesystem (W5 §0, citing the proposals study §0); the campaign plan
records crash 3 on 2026-12-18 ~21:46 EST with the box down at filing time.

If the box falls (kernel wedge, hard hang, power/system loss, device
unreachable) during the pre-flight leg or the sweep:

1. **STOP.** No further action on the box from the sweep crew. Do not
   attempt remote power, reboot, or service manipulation.
2. **Record the last state** from this side: wall-clock time (EST), the
   phase/depth in progress, the last manifest stamps, the last complete
   sampler CSV rows and engine log lines retrievable, the abort/tripwire
   state, and MemAvailable/drift readings up to the fall — copied into
   the run dir if the box is reachable read-only, otherwise into the
   MC9 coordinator's record with the gap stated plainly.
3. **Do NOT reboot-chase and do NOT re-run on a just-booted box.**
   Household Law 8 + §4: no heavy runs until the box is up ≥30 min and
   calm; a just-booted box proves nothing about the ladder and risks a
   second fall on a cold machine. The sweep does not resume on the
   operator's own initiative.
4. **The step-down decision is Yrsa's hand.** (Standing pattern:
   the GPU-limit step-down 90 → 80 GiB is Yrsa's hand per the campaign
   plan's "First motion"; likewise any post-fall change of limits,
   kernel, or run posture is decided by Yrsa, not by the sweep crew.)
5. **Notify the coordinator chain immediately:** MC9 coordinator →
   campaign minder → Yrsa → Volmarr (§8), with the last-state record
   attached. The fall itself, with its last-state evidence, is banked
   as campaign evidence — a fall in the restore path is a finding about
   the very failure this campaign exists to fix, not an embarrassment
   to be retried away quietly.

---

## 8. VERDICT handling — banking, reporting, and the halt

1. **Where the verdict goes:** `verdict.json` + `verdict.md` in the
   sweep run dir `runs/<run-id>/` on purpleraider (§5.5), with the
   per-run manifests, timelines (`timeline.tsv`/`timeline.json`), and
   the checker report contents W5 §10 requires. The verdict files are
   the sweep's result of record; summaries elsewhere quote them, never
   replace them.
2. **How it is banked:** the MC9 coordinator records the verdict
   (PASS / FAIL / INCONCLUSIVE + reasons + flags, verbatim from
   verdict.json) in the swarm state (`hidden_files/UGLA_MEMORY_SWARM_STATE.md`,
   MC9 section) and in the MC9 staging record; MC10's integration ledger
   is updated for the M5 row. Any code/config change the sweep motivates
   banks the house way: per-worker worktrees, explicit refspecs,
   `git ls-remote` verification (Household Laws 11–12; campaign plan,
   Rules). Evidence files (CSVs, logs, manifests) stay on purpleraider
   in the run dir; nothing is deleted (Household Law 9 spirit: raw
   evidence is kept).
3. **Reporting chain: MC9 → minder → Yrsa → Volmarr.** The MC9
   coordinator reports the verdict, the deciding numbers with sources,
   every INCONCLUSIVE reason and flag, and any abort/fall record, to
   the campaign minder; the minder carries it to Yrsa; Yrsa reports to
   Volmarr (campaign plan, Done means: "Then Yrsa reports to Volmarr").
   A PARTIAL or INCONCLUSIVE sweep is reported with the same promptness
   as a PASS — the reasons are the next work items (W5 §10).
4. **The halt rule (binding):** the halt on all other Ugla work (the
   Qwen4 road, the Gemma4 registry road, every other Ugla slice line —
   campaign plan, head) lifts **only on Volmarr's word**, and only after
   M1–M5 are banked and the acceptance sweep has **passed** (campaign
   plan, Done means). A PASS verdict does not lift the halt by itself;
   an INCONCLUSIVE or FAIL verdict cannot. Founder-gated items stay
   gated regardless. Nobody in the MC9 crew announces, implies, or acts
   on a lifted halt without Volmarr's explicit word relayed through
   Yrsa.

---

## Appendix A — PENDING at this book's writing (verified 2026-12-19 ~00:05 EST; re-verify on the day)

| Item | State | Owner |
|---|---|---|
| `fixtures/` dir + `manifest.tsv`/`manifest.json` | ABSENT from mc9 dir | W6/W7 (§2e) |
| `CAP_LIVE_LIMIT_PATH` in sweep.env | EMPTY — preflight fails closed | W16 / MC9 coord (§4) |
| `GUFO_BIN` in sweep.env | ABSENT — harness preflight requires it | W16 (§4) |
| `PARAMS_RATIFIED` | ABSENT from sweep.env — checker output labelled UNRATIFIED_PARAMETERS | MC8 / MC9 coord (§2b) |
| MC8 ratifications R1–R9 | No ratification record read in the sources for this book | MC8 (§2b) |
| Rung-token spelling | Unratified; tracker dual-spelling EXISTS (rung_tracker.py + W9 notes) | MC4 / W9 (§2c) |
| Shed/trim/dtype log formats | MC6-EXPECTED / MISSING, unratified (W3) | MC6 (§2d) |
| Sampler banking | File exists at banked path; banking/ls-remote proof not in sources read (W2 found it unlanded 2026-12-18) | MC1 / MC10 (§2f) |
| M1–M4 integrated main hash for the sweep | To be recorded at run time (§2a) | MC10 |
| Harness + checker | PRESENT: m5-sweep.sh, sweep.env, check_config.py, checker/{__main__,series,crit_flat_rise,crit_shed_return,rung_tracker,report}.py, checker/selfcheck/ | MC9 (W10/W11/W12/W16 et al.) |

## Appendix B — Sources (every claim in this book traces to one of these)

- `files/UGLA_MEMORY_CAMPAIGN_PLAN.md` — M5 slice text, Done means, halt, rules, first-motion step-down.
- `files/UGLA_MEMORY_VINCE_SAMPLER_AND_LADDER_2026-12-18.md` — §1 sampler columns/markers; §2.1 budget model; §2.2 thresholds; §§2.3–2.5 dtype/shed/trim; §2.6 acceptance prose + ratchet line.
- `hidden_files/mc9/W5_METRIC_AND_CRITERIA_SPEC.md` — §§1–10: inputs/manifest contract, primary metric §2, validity/coverage §3, baseline/flat §§4, rise §5, shed entry/exit §6 (E1–E4), post-trim §7, parameter table §8, ratifications R1–R9 §9, aggregation §10. STATUS THERE: PROPOSAL — NOT RATIFIED.
- On purpleraider, mc9 staging dir: `W1_ENGINE_RUN_RECON.md` (serve flags, soak pattern, §5c unverified serve/YaRN), `W2_SAMPLER_CONTRACT.md` (banked path, resolution, markers, unavailable rule), `W3_LOG_CONTRACT.md` (rung line MC4-contracted/missing; MC6 formats missing; §4 ratification items), `W4_FIXTURE_RECON.md` (house counter §1.5, llama-tokenize failure §1.3, layout/manifest §3.4, server_verified_tokens), `W9_TRACKER_NOTES.md` + `checker/rung_tracker.py` (dual-spelling), `W12_REPORTER_NOTES.md` + `checker/report.py` (verdict files), `W16_CONFIG_NOTES.md` + `sweep.env` + `check_config.py` (CAP=80 derivation, live re-read rule, open live-limit source), `m5-sweep.sh` (phases, preflight, tripwires, abort, flock, run-dir layout), `checker/__main__.py` (invocation, aggregation, UNRATIFIED_PARAMETERS).
- `hidden_files/UGLA_MEMORY_SWARM_STATE.md` — MC10 ledger + ls-remote rule, MC4 contract, MC6 liaison (rung enum spelling, M4 integration order), MC8 ownership of metric definitions.
- `hidden_files/m1/W2_kfd_svm_counters.md` (via W5 §0) — no specced KFD/SVM counters on kernel 7.3.0-15-generic.

— W15, MC9 crew, 2026-12-19. Documentation only; staged for the MC9 coordinator.
