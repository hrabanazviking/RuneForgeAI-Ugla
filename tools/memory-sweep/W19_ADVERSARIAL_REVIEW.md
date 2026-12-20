# W19 — Adversarial Review of the M5 Staging Package (MC9, Ugla Memory Campaign)

Worker: W19 (adversarial reviewer / quality gate), MC9 crew. Date: 2026-12-19.
Seat: purpleraider (homelink-775910), staging dir `~/src/gufo-f16-bench/memory-campaign/mc9/`.
Scope honoured: LIGHT work only — file reads, grep, the checker's existing synthetic
self-checks, and read-only `w6_tok_tool count` recounts. NO engine runs, NO builds,
NO GPU work, NO edits to staged code. The resident supervisor was never touched.
Findings are recorded here; fixes belong to the arm-time crew / named owners.

Method note: every claim below was verified from disk in this session (file/line
citations are to the staged files as read today). The checker's synthetic suites were
re-run live: `checker/selfcheck/run_selfcheck.py` -> SELFCHECK PASS;
`checker/selfcheck_e2e/run_e2e.sh` -> E2E VERIFY PASS. Those suites validate tools
only (synthetic data), exactly as W13 states — they are not ladder evidence.

Verdict vocabulary: PASS-RISK = a false PASS is reachable on this surface;
GUARDED = the false-pass road is closed by code/design as staged;
OPEN = the surface is not yet built/ratified, so the question cannot be closed.

---

## Surface 1 — Exit-by-termination (can a kill/stop/run-end manufacture a counted SHED exit?)

**Verdict: GUARDED in the assembled checker; PASS-RISK in two real-data arms of E4 (see F3).**

Evidence for the guard:
- `checker/crit_shed_return.py` `check_shed_entry_exit()` implements E1–E4 as W5 §6.3
  requires: E1 = `EXIT_CONFIRM_SAMPLES` (3) consecutive sampler samples with
  `U < exit_frac` (SHED_1 0.82 / SHED_2 0.85), first after the paired entry, last
  joined to the transition within `JOIN_TOL_S` (2 s); E2 = dwell >= `MIN_DWELL_S`
  (10 s); E3 = `run_alive()` at `t_x + POST_EXIT_CONTINUATION_S` (30 s) requiring a
  sampler row >= t, sampler end > t, AND a non-shutdown engine log line > t carrying
  a progress field (`generated_tokens=`/`prompt_tokens=`/`token_count=`/
  `tokens_generated=`); E4 = `_termination_in_window()` rejects on sampler stop,
  last CSV row, shutdown line, or manifest `t_run_end` inside (t_x, t_x+30 s].
  A rejected exit with any `EXIT_BY_TERMINATION` reason makes (e) FAIL, not PASS.
- Synthetic proof re-run today: E2E mutant A (SHED_2 exit by termination) ->
  (e) FAIL/EXIT_BY_TERMINATION, overall FAIL. Selfcheck case2 likewise.
- Harness cleanup cannot kill bystanders: `m5-sweep.sh` `cleanup()`/`stop_serve()`/
  `stop_sampler()` act only on `$SERVE_PID`/`$SAMPLER_PID` captured at launch;
  `kill -INT` then `-TERM` (sampler), `-TERM` then `-KILL` after 30 s (serve, own PID
  only). No `pkill`/`killall`/`systemctl` anywhere in the file (grep-verified).
  The resident supervisor is unreachable by this harness.
- W7 §5's `never_force_kill` semantics are honoured in the harness as staged:
  serve shutdown happens only after the IDLE probe (`run_depth()` order:
  UP -> DOWN -> IDLE -> `stop_serve; stop_sampler`).

Where the guard is thinner on REAL data than on synthetic data (F3):
- The real sampler prints BARE markers: `/home/volmarr/src/gufo-m1-evict/tools/cache/
  evict-sampler.sh` lines 107/378 are `printf '%s\n' "# evict-sampler stop"` /
  `"# evict-sampler start"` — no timestamp. The synthetic fixtures instead carry
  ISO-timestamped markers (`2026-12-19T00:00:00-05:00 # evict-sampler stop`,
  selfcheck case1 `sampler.stdout.log`). `crit_shed_return._load_raw()` sets
  `run.sampler_stop` only when `parse_log_ts()` succeeds on that line — on a real
  bare marker it never does, so E4's sampler-stop arm is DEAD on real runs.
  `rung_tracker.parse_log()` has the same dependency.
- The harness manifest (`manifest-<label>-<run-id>.txt`, key=value, ISO `date -Ins`
  stamps) carries NO `t_run_end` field at all (see Surface 7), so E4's
  `t_run_end` arm is also dead on harness-produced evidence. E4 then rests on
  last-CSV-row + shutdown-line patterns (`event=shutdown_requested,event=terminated,
  event=shutdown,crash` — defaults in crit_shed_return DEFAULT_CONFIG, unratified
  MC6/MC4 material per W5 §6.1/§9).
- E3's progress-field list is likewise unratified log material: if the real engine
  log carries none of those fields after an exit, genuine exits are rejected
  (FAIL direction — safe, but a real-run blocker, not a false pass).

Net: no path was found by which the ASSEMBLED checker counts an exit caused by the
harness killing its own serve/sampler PIDs — the DOWN exits are followed by the
120 s IDLE phase before any stop, and E1+E3 must still be satisfied from sampler +
log evidence. The residual risk is evidentiary thinning (two E4 arms dead on real
formats), not an open manufacture road.

## Surface 2 — Unavailable-counter substitution (primary absent on this kernel)

**Verdict: GUARDED for (c)/(d)/(f); PASS-RISK (spec-interpretation) for (e).**

- `checker/series.py`: `primary_series()` uses `kfd_svm_range_restore_work_per_s`
  by header name; the only fallback is the spec §3.1-rule-3 derivation from the
  cumulative `kfd_svm_range_restore_work` column (same counter, differenced) —
  that is the spec's own road, not a substitution. No code path reads
  `kfd_svm_restore_calls_per_s`, `restore_count_per_s`, or occupancy as the primary.
  The cross-check (`crosscheck_segment()`) can only flag `CROSSCHECK_MISSING` or
  force INCONCLUSIVE via `CROSSCHECK_DIVERGENT`; it never feeds a criterion formula
  (`crit_flat_rise.py` `_flat_test`/`criterion_rise` return INCONCLUSIVE on
  divergence; `_run_precheck` returns `PRIMARY_UNAVAILABLE` when
  `primary_all_unavailable` or source is None).
- Re-run today, E2E mutant B (primary `unavailable` throughout): (c) INCONCLUSIVE,
  (d) INCONCLUSIVE, (f) INCONCLUSIVE/BASELINE_UNDEFINED — exactly W5 §3.3.
- BUT the same mutant shows (e) **PASS** on usage evidence alone while the primary
  is unavailable for every sample. `check_shed_entry_exit()` never tests primary
  availability: entries corroborate via `mem_info_gtt_used` (or EVICT_FAULT), and
  the THRASH corroboration arm silently no-ops when the smoothed primary is None.
  W13 presents this as the discipline holding; W5 §3.3's whole-run rule ("if the
  primary column is unavailable for every sample of a run, EVERY criterion needing
  that run is INCONCLUSIVE") reads the other way for a criterion whose THRASH arm
  and (f)-dependency touch the primary. This is an unresolved spec-interpretation
  conflict, not a code bug per se — it is exactly MC8 ratification item R2, and
  until MC8 rules, an (e) PASS on a primary-dead kernel must not be quoted as
  spec-compliant. Severity is bounded: overall sweep verdict still cannot PASS
  (c)/(d)/(f) stay INCONCLUSIVE), so this cannot manufacture a sweep PASS today.

## Surface 3 — Unratified parameters (all 27 W5 parameters are PROPOSALS pending MC8)

**Verdict: GUARDED in verdict.json via the assembled path; PASS-RISK in verdict.md
headline and in every standalone path.**

- `checker/__main__.py` line ~166: unless `cfg.i("PARAMS_RATIFIED")`, flags gain
  `UNRATIFIED_PARAMETERS` + `THRASH_BINDING_UNRATIFIED`. `series.DEFAULTS` sets
  `PARAMS_RATIFIED: 0`; `sweep.env` contains NO `PARAMS_RATIFIED` key (grep-verified
  today), so the assembled verdict.json DOES carry both flags (confirmed in
  `checker/selfcheck_e2e/output/case_pass/verdict.json` lines 35–36).
- However the human-facing `verdict.md` leads with `# Overall verdict: PASS`
  (line 1) and the flags appear only at line 69 as `Sweep flags: ...`
  (`report.render_md()`). A reader skimming the headline — the exact read a busy
  operator makes — sees a ratified-looking PASS. W5 §8 requires output labelled
  `UNRATIFIED_PARAMETERS` "throughout"; a headline PASS with the label at the
  bottom does not meet the spirit of that requirement.
- Standalone paths emit UNLABELLED verdicts: `python3 checker/crit_shed_return.py
  <run-dir> <B>` was run today on the E2E case_pass 500k dir and printed
  `"verdict": "PASS"` JSON whose flags contain no UNRATIFIED marker (the module
  never checks ratification; its docstring defers flagging to "the caller/registry
  layer"). `checker/report.py` used standalone likewise aggregates to a clean
  PASS unless the input text happens to contain the string UNRATIFIED.
  `rung_tracker.py` emits no verdicts at all (by design — clean).
- Procedural note: `PARAMS_RATIFIED=1` is just a config key (not in
  `check_config.py` REQUIRED, not in sweep.env); nothing technical prevents it
  being set without an MC8 ratification record. The run book §2(b) makes the
  coordinator stamp it — that discipline is social, not enforced.

## Surface 4 — Rung-token spelling (MC4 contract vs C++ enum: SHED_1 vs kShed1)

**Verdict: GUARDED.**

- W3_LOG_CONTRACT.md §2.1 flags the ambiguity honestly: the sweep expects
  `NORMAL|WATCH|SHED_1|SHED_2`; MC4's enum is `kNormal|kWatch|kShed1|kShed2`
  and the log spelling was never specified by MC4.
- Both consumers accept BOTH spellings and normalise:
  `crit_shed_return.py` `_RUNG_RE` alternation includes both sets, `_SPELL` maps
  k-forms to canonical, and the raw log line is preserved in each transition's
  `raw` field. `rung_tracker.py` `SPELLINGS` dict does the same AND records what
  was seen: `timeline.json` carries `rung_spellings_seen`, and `timeline.tsv`
  transition rows carry `spelling_from=`/`spelling_to=` per line. So the tracker
  records the seen spelling explicitly; the checker preserves it only implicitly
  (raw line in details), not as a verdict-level flag — a minor reporting gap.
- A THIRD spelling (e.g. `SHED1`, `shed_1`, `kSHED1`) matches neither regex:
  the line produces no transition. If it is the only spelling, (e) returns
  INCONCLUSIVE/`NO_TRANSITION_LOG` — fail-safe, never PASS. If spellings were
  MIXED (one rung in a third spelling), that transition silently vanishes and
  the likely outcome is FAIL/INCONCLUSIVE, still not a false PASS. Residual
  ask stands: MC4 must still name the one true spelling before M1–M4 land, so
  the engine and the checker are not merely both-tolerant but actually agreed.

## Surface 5 — Chat-template +13 drift (fixtures counted raw; judged path must be raw /v1/completions)

**Verdict: OPEN — CONFIRMED DEFECT (highest severity). The judged path uses the
chat endpoint everywhere.**

- `m5-sweep.sh` `post_chat()` builds `{"messages": [{"role":"user","content":
  prompt}], ...}` and POSTs to `http://{host}:{port}/v1/chat/completions`.
  It is the ONLY HTTP client in the harness, used for UP, every DOWN step, and
  the IDLE probe. The file's own header design comment says the same.
- `M5_RUN_BOOK.md` §5.2 step (d) prescribes `/v1/chat/completions`, while §2(e)
  contradicts itself in one sentence: server verification is to come "from the
  raw `/v1/completions` (harness: the `/v1/chat/completions` response)
  `usage.prompt_tokens`". Those are not the same endpoint and not the same count.
- Consequence: fixtures were counted RAW (W6: `add_bos=false, add_eos=false`,
  exact re-encode asserts). A chat request wraps the prompt in the model's chat
  template (the campaign's measured +13 tokens), so `usage.prompt_tokens` on
  every leg will be fixture_tokens + template overhead. The run book's own
  acceptance rule for a fixture — counted == server_verified == target — can
  therefore NEVER hold on the judged path: either every depth's evidence is
  flagged mismatched forever (best case), or someone at arm time "repairs" the
  mismatch by re-labelling depths, which is how a +13 corruption becomes a
  silent depth error at exactly the 262k knee the sweep exists to locate.
  The +8192 serve-context margin absorbs the overhead without overflow, which
  makes the corruption quieter, not smaller.
- No raw `/v1/completions` call exists anywhere in `m5-sweep.sh` (grep-verified).
  Fix is arm-time/MC-owned: switch the judged path to raw completions, or
  re-count fixtures through the chat template AND re-ratify every depth —
  the first is the road the tasking and W4/W6 counting already assume.

## Surface 6 — Fixture integrity (independent recount + short-fixture limit + generator logic)

**Verdict: GUARDED on counts; OPEN on the short fixture's oracle claim and one
dead assert (F6).**

- Independent recount performed TODAY with the W6 tool (read-only count mode):
  `w6_tok_tool count --model /mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf
  --file fixtures/prompt_032768.txt` -> `count 32768` == manifest.tsv (32768,
  sha256 7ea88ff2…); `--file fixtures/prompt_short0128.txt` -> `count 128` ==
  manifest (128, sha256 3094bc03…). Both match `fixtures/manifest.tsv` exactly.
- `tok_tool.cpp` `make` mode is fail-closed: it searches splice offsets 0, ±1…±32
  and writes ONLY when the decoded text re-encodes to exactly `target` AND ends
  with the exact tail text (`suffix_ok`); otherwise it exits 1 writing nothing.
  No off-by-one or oracle-tail-overflow write path was found: `take = target -
  tail_tokens + off` is bounds-checked against the body vector, and the final
  assert is on the re-encoded written text, not on the token arithmetic.
- Short fixture, verified from disk today: `prompt_short0128.txt` contains the
  HEAD, Record 0 complete, Record 1 truncated mid-marker ("BASALT" with no
  number), then the oracle QUESTION verbatim; `grep -o HARROW-1007` count = 0
  (each large fixture: exactly 1). This matches W6 deviation 3 exactly.
  Judgement on fitness: the short leg's sequence.json purposes are interleave
  liveness and the IDLE baseline probe — both need only a small prompt that the
  live engine answers; neither needs the Record 7 answer in-body. The short leg
  CAN still serve those purposes. It can NEVER serve an oracle-answer check,
  and `fixtures/manifest.json` claiming `"oracle_tail_included": true` for the
  short fixture is misleading as written (the tail/question is included; the
  answer-bearing record is not) — anyone wiring an oracle assertion to the
  short leg would manufacture a false FAIL, or worse, "fix" it by shrinking
  the question.
- Generator defect (dead assert): `fixtures/gen_fixtures.py` asserts
  `"HARROW-1007" in text or TARGET_REC < n_records`. Since TARGET_REC=7 and
  n_records >= 20 for every target, the right-hand side is ALWAYS true — the
  oracle-presence assert can never fire, for any fixture, including a
  hypothetical future one where truncation eats Record 7. Today's fixtures are
  proven good by the grep counts above, but the generator's own guard is a
  tautology and must not be cited as the proof.
- Harness-side fixture bug (found while tracing, F6b): `manifest.tsv` path
  column is a BARE filename (`prompt_032768.txt`); `m5-sweep.sh` never joins
  it with `FIXTURES_DIR` (that variable is used only to locate manifest.tsv).
  `run_depth()` tests `[[ -f "$fpath" ]]`, sha256sums, and POSTs `$fpath`
  relative to the caller's CWD — launched from mc9/ as the run book prescribes,
  every depth aborts `fixture_file_missing`. Fail-safe (abort, never a pass),
  but it blocks firing until the arm-time crew prefixes the fixtures dir.

## Surface 7 — sequence.json consumption (W7 design vs W8 harness as staged)

**Verdict: OPEN — the harness does not consume sequence.json at all; substantial
arm-time work remains (F2).**

Precise state, grep-verified today: the string `sequence` appears NOWHERE in
`m5-sweep.sh`, `checker/*.py`, or `check_config.py`. The harness derives the
DOWN legs solely from `fixtures/manifest.tsv` (`fixture_labels_sorted_asc()`:
all labels sorted by tokens, reversed, strictly-smaller only) with ONE
`DOWN_SETTLE_SECONDS` settle per leg and the short fixture only as the final
smallest step. W18 landed W7 §6 items 1–2 only (settle 20->45, idle 60->120,
recorded in W18_AMENDMENTS.md). Still missing, verbatim from W7 §6 items 3–5
and §5: (3) the sequence adapter itself — step list with short interleaves
(W4 §3.3 shape `500k -> short -> 262k -> short -> ...`, vs the harness's
single short-at-the-end), per-step `timeout_s`, `FAILED_TO_DESCEND` marking
with last-U values, and idle extension on a late trim (`idle_extended_s`);
(4) UP-1 steady enforcement — the harness stamps phase_up_start/end around a
single request's decode (UP_GEN_TOKENS=512) with no 90 s STEADY floor, so a
real run's STEADY' would likely be SEGMENT_TOO_SHORT for (c)/(d) by
construction; (5) per-DOWN-step manifest stamps (step id, start/end, outcome).

Compounding layout gap (the reason this is severity-critical, not just a
missing adapter): the harness writes ONE flat `runs/<run-id>/` containing all
four depths' files and `manifest-<label>-<run-id>.txt` manifests whose stamps
are ISO strings and which carry NONE of the W5 §1 manifest contract fields
(`context_tokens`, `cap_C_bytes`, `t_load_start`, `t_steady_start`,
`t_steady_end`, `t_run_end`, `waydown_run`, `trim_log_pattern`, `sampler_csv`,
`engine_log`). The checker expects one run DIR per depth under the sweep dir:
`series.load_sweep()` would treat the flat run dir as a SINGLE run (it contains
top-level CSVs), `series.load_manifest()` would report every required field
missing, and `crit_shed_return._load_raw()` only reads `manifest*.json` (the
.txt manifest is invisible to it -> `cap_T()` None -> (e) INCONCLUSIVE/
MISSING_INPUT). Direction is fail-safe — a real harness run today judges
INCONCLUSIVE, never PASS — but the package as staged cannot produce a
judgeable run at all. The run book §5.4 invocation presumes the per-depth
layout the harness does not produce; nobody has written the bridge.

## Surface 8 — --dry-plan misread and other green-looking outputs without evidence

**Verdict: PASS-RISK (known defect D1, plus two more green surfaces).**

- `--dry-plan`: verified again in W14/W18 and by reading the code — the
  `DRY_PLAN` branch calls `print_plan; exit 0` BEFORE `preflight()` is ever
  reached; it runs no gate. W14 D1 / defect register already record this;
  the run book still needs the `--preflight` subcommand landed at arm time.
- `check_config.py` exit 0 is the second green surface: it prints
  `sweep.env OK: 76 keys, 76 required, no duplicates` — but `GUFO_BIN` is not
  among its REQUIRED keys at all (it is not a sweep.env key; the harness
  requires it from the sourced environment), and `EVICT_SAMPLER` +
  `CAP_LIVE_LIMIT_PATH` are in ALLOW_EMPTY. So "config OK" (exit 0) coexists
  with a harness that cannot start (W14 check 2: GUFO_BIN unset -> preflight
  FAIL). Anyone treating check_config's 0 as readiness repeats the D1 error
  one level down.
- Third: the dry-plan text and run book §5.2 still describe DOWN settle /
  IDLE with the pre-W18 defaults in the book (20 s / 60 s at §5.2 steps e/f)
  while the harness now defaults to 45/120 — stale prose beside a green
  plan print invites an arm-time operator to "correct" the harness back.
- The synthetic `checker/selfcheck*/out_*` and `output/` verdict files contain
  genuine-looking `verdict.json` PASS documents; they are labelled synthetic
  in their notes/README, but nothing in the filenames distinguishes them
  from a real verdict. Quoting discipline (cite run-id + runs/ path) is the
  only guard today.

## Surface 9 — CAP arithmetic (CAP_GIB=80, fractional-GiB thresholds, units)

**Verdict: GUARDED (one consistency caveat).**

Traced comparison, end to end: `check_config.py` does the budget in exact
rational arithmetic — `Fraction("0.12") * C` etc., printing bytes as exact
rationals (no rounding). The judged comparison in `crit_shed_return.py`:
`cap_T()` computes `C = float(cap_C_bytes)` from the run manifest,
`R = max(RESERVE_FRAC * C, RESERVE_MIN_GIB * 2**30)`, `T = C - R`, and
`usage_series()` forms `U = gtt_bytes / T` compared against float fractions
read from sweep.env (SHED_1_EXIT_FRAC=0.82, …). Worked trace at CAP_GIB=80
(performed today): C = 85,899,345,920 B; R = max(0.12*C, 6 GiB) =
10,307,921,510.4 B (a fractional byte — float, not rounded to whole bytes or
GiB); T = 75,591,424,409.6 B; a sample 1 byte either side of the SHED_1 exit
line gives U = 0.82 ∓ 1.3e-11. So the checker compares in BYTES as a float
ratio — never in rounded GiB, never in rounded bytes; the float error is
~1e-11 of the fraction, eleven orders below any sampler/sample effect.
Caveat: `rung_tracker.py` HARDCODES `R = max(0.12 * cap, 6 * GIB)` as
literals instead of reading RESERVE_FRAC/RESERVE_MIN_GIB from config. Today
they agree with sweep.env (0.12 / 6), so tracker and checker compute the
same T; if MC8/MC10 ever changes the reserve parameters in sweep.env, the
tracker would silently keep judging evidence against the old T. Consistency
risk, not a present false-pass.

## Surface 10 — Sampler trust (evict-sampler.sh on an unpushed local branch)

**Verdict: OPEN / PASS-RISK — nothing in the package would notice a changed
sampler before a judged run.**

Verified today on purpleraider, in `/home/volmarr/src/gufo-m1-evict`:
- Branch `yrsa/m1-evict-sampler`, HEAD is now `0fda1546d7552f1b99b77ca98c9c2a7debcbb725`
  — it has ALREADY MOVED from the `98117b85` that W14 recorded and the tasking
  cites. `git status --porcelain` is clean.
- Working-tree file sha256 `f824de9c1e12fbab5e53e5f6310466aec7c5b1613f8ce0ac86255fd8ecb72581`
  == `git show HEAD:tools/cache/evict-sampler.sh` sha256 (same value) — the
  file on disk matches the CURRENT local HEAD blob exactly. Good — today.
- `git ls-remote fork refs/heads/yrsa/m1-evict-sampler` returns EMPTY (exit 0):
  the branch is still not on the fork. Run-book §2(f) banking evidence remains
  incomplete (defect register W14 P-1 stands).
- Nothing downstream pins any of this: `m5-sweep.sh` `resolve_sampler()` accepts
  `$EVICT_SAMPLER` env, the banked path, or the integrated-main path, and
  `preflight()` checks only `[[ -x $SAMPLER_RESOLVED ]]` — executability, never
  a hash, never a git blob, never a branch state. The run manifest records only
  `sampler=<path>` (no sha256, no commit). The checker never sees the sampler
  at all. So a sampler edited in place the night before a judged run — the
  HEAD move above is the benign proof of concept — would change the evidence
  source with zero tripwires, and the change would be invisible in the verdict
  artefacts. The sampler defines the primary counter column itself; an
  unnoticed sampler change is an unnoticed metric change.

---

## Severity-ordered findings

- **F1 (CRITICAL, Surface 5)** — Judged path uses `/v1/chat/completions`
  everywhere; fixtures are raw-counted. Depth exactness and the run book's
  counted==server_verified==target acceptance are unreachable as staged, and
  the +13 template overhead is positioned to corrupt the 262k knee location.
- **F2 (CRITICAL, Surface 7)** — No sequence.json adapter, no FAILED_TO_DESCEND,
  no short interleaves, no UP-1, no per-step stamps; AND the harness output
  layout/manifest format cannot be loaded by the checker as a sweep at all.
  The package cannot produce judgeable evidence today (fail-safe direction).
- **F3 (HIGH, Surface 1)** — E4/E3 evidentiary thinning on real formats: bare
  (timestamp-less) sampler markers kill the sampler-stop arm; harness manifests
  carry no `t_run_end`; shutdown/progress pattern sets are unratified defaults.
- **F4 (HIGH, Surface 2)** — Criterion (e) PASSes with the primary counter
  unavailable for the entire run (E2E mutant B, re-run today). Conflicts with a
  plain reading of W5 §3.3; needs MC8's R2 ruling before any (e) PASS is quoted.
- **F5 (HIGH, Surface 3)** — `verdict.md` headline is an unqualified PASS with
  UNRATIFIED_PARAMETERS relegated to line 69; standalone crit_shed_return /
  report invocations emit fully unlabelled PASSes. PARAMS_RATIFIED is an
  unguarded config key.
- **F6 (MEDIUM, Surface 6)** — (a) gen_fixtures.py oracle assert is a tautology
  (`or TARGET_REC < n_records`); (b) manifest.json claims oracle_tail_included
  for the short fixture whose Record 7 answer is absent; (c) harness fixture
  paths are CWD-relative bare filenames (fixture_file_missing abort from mc9/).
  Fixture counts themselves are exact (independently recounted today).
- **F7 (MEDIUM, Surface 10)** — Sampler unpinned and unpushed: no hash/blob
  check in preflight, manifest, or checker; local HEAD already moved once
  (98117b85 -> 0fda1546) with no mc9-side signal. Disk == current HEAD blob
  verified today (sha256 f824de9c…).
- **F8 (MEDIUM, Surface 8)** — Green-without-evidence surfaces: --dry-plan
  exit 0 (W14 D1, still open), check_config exit 0 while GUFO_BIN is absent
  and sampler unresolved, stale 20 s/60 s prose in run book §5.2 vs W18's
  45/120 harness defaults.
- **F9 (LOW, Surface 4)** — Dual rung spellings accepted and (tracker)
  recorded; checker does not surface the seen spelling as a verdict flag;
  MC4's canonical spelling still unnamed. Third spellings fail safe.
- **F10 (LOW, Surface 9)** — CAP/T arithmetic is sound (exact Fraction in
  check_config; float-ratio in checker, error ~1e-11); rung_tracker hardcodes
  the reserve literals — a future config change would silently desync it.
- **F11 (LOW, standing)** — Pre-existing register items remain open and are
  NOT closed by anything in this review: W13 D1 (standalone timeline.json
  degradation; assembled path fixed), W8 O3 (restore-rate abort threshold
  10x THRASH is a harness default — note it reads the generic
  `restore_count_per_s` column in `restore_rate_last()`, a column W5 §2.2
  classes as unused-by-any-criterion; acceptable for a safety tripwire,
  unacceptable if ever cited as criteria evidence), W14 D1, MC8 R1–R9,
  MC6 trim/kv-shed/dtype log formats, MC4 transition format + shutdown
  patterns, YaRN-at-524288 unverified.

## Closing judgement

**This package is NOT safe to fire the moment M1–M4 land and ratifications
close — not because its checker is permissive (the assembled checker is, on
synthetic evidence, genuinely fail-safe: termination exits FAIL, unavailable
primary INCONCLUSIVEs (c)/(d)/(f), unratified flags ride in verdict.json),
but because the judged path and the evidence bridge are not yet the things
the checker was proven against: the harness speaks chat completions to
raw-counted fixtures (F1), produces runs in a layout and manifest format
the checker cannot load (F2), and draws its sampler from an unpinned,
unpushed branch (F7). Firing on M1–M4 + ratifications alone would produce,
at best, an INCONCLUSIVE sweep misread as a near-miss, and at worst a
+13-shifted depth axis argued into a PASS. The checker core is ready to be
trusted; the package around it is not yet ready to be fired.**

What exactly must still happen first (numbered, owned):
1. **Arm-time crew**: switch the judged HTTP path to raw `/v1/completions`
   (harness `post_chat` + run book §2(e)/§5.2), OR re-count every fixture
   through the chat template and re-ratify depths. No third option. (F1)
2. **Arm-time crew**: build the harness<->checker bridge — consume
   `fixtures/sequence.json` (adapter, interleaves, per-step timeouts,
   FAILED_TO_DESCEND, idle extension), enforce UP-1, add per-step stamps,
   and emit per-depth run dirs with W5 §1 manifest fields (epoch phase
   times, context_tokens, cap_C_bytes, waydown_run, trim_log_pattern).
   Prove it with one synthetic end-to-end harness-layout fixture through
   the checker before any real run. (F2)
3. **MC1/MC10**: push `yrsa/m1-evict-sampler` to the fork and complete
   run-book §2(f) banking evidence; **arm-time crew** then pins the sampler
   (sha256 + commit) into sweep.env/preflight and stamps both into every
   run manifest. (F7)
4. **MC8**: ratify R1–R9 — explicitly including R2's ruling on whether (e)
   may PASS with the primary unavailable (F4), R3 THRASH binding, R6 direct
   descent, and the §8 parameter table; only then may the coordinator set
   PARAMS_RATIFIED=1, with the ratification recorded in the swarm state. (F4)
5. **MC4**: name the canonical rung-token log spelling, the transition-line
   format, and the shutdown-line pattern set; **MC6**: ratify the trim /
   kv-shed / dtype log formats and supply `trim_log_pattern`. Without these,
   (e)/(f) are INCONCLUSIVE by construction. (F3, F9)
6. **MC10**: decide W13 D1's direction (tracker emits a complete
   timeline.json, or W11 stops preferring it) so the standalone path stops
   silently degrading. (F11)
7. **Arm-time crew**: land `--preflight` (W14 D1); fix the CWD-relative
   fixture paths; fix gen_fixtures.py's dead oracle assert and the short
   fixture's manifest claim; make verdict.md carry UNRATIFIED_PARAMETERS
   in its headline block until ratification; refresh run book §5.2's stale
   20 s/60 s prose to the W18 defaults. (F5, F6, F8)
8. **Arm-time crew**: retire `yarn_serve=unverified` via the run book's
   pre-flight YaRN verification leg for the 524288 depth, and name
   GUFO_BIN in sweep.env (W16/O1) so preflight can pass end-to-end. (F11)
9. **MC9 coordinator**: re-run both synthetic suites plus the new
   harness-layout fixture (item 2) after items 1–8, and record this
   review's findings into MC9_DEFECT_REGISTER.md. Only then is the
   package fire-ready.

— W19, MC9 crew, 2026-12-19. Review only; no staged code was modified.
