# W17 — Neighbour-Impact + MC10 Integration Notes (MC9, M5 acceptance-sweep staging)

Worker W17, MC9 crew. Date: 2026-12-19 ~00:05 EST. LIGHT recon/documentation only:
no engine runs, no builds, no GPU work performed for these notes. Every claim below
carries its source: purpleraider disk state read live this session (device system.run),
the swarm state file `hidden_files/UGLA_MEMORY_SWARM_STATE.md`, or an MC9 staging file
named inline. Box at recon: up 19 min, load ~1.0, MemAvailable ~113 GiB (free -g).

---

## (a) MC9 footprint on purpleraider — what staging created/modified, and the zero-writes proof

### What MC9 created (complete, from `find` with mtimes, 2026-12-18 23:54 → 2026-12-19 00:04)

Exactly ONE new tree, outside every git worktree:

- `~/src/gufo-f16-bench/memory-campaign/mc9/` — the only directory under the new
  `memory-campaign/` parent. Contents:
  - Recon/contract notes: `W1_ENGINE_RUN_RECON.md`, `W2_SAMPLER_CONTRACT.md`,
    `W3_LOG_CONTRACT.md`, `W4_FIXTURE_RECON.md`, `W9_TRACKER_NOTES.md`,
    `W12_REPORTER_NOTES.md`, `W16_CONFIG_NOTES.md`.
  - Harness: `m5-sweep.sh` (25,433 B, syntax-checked only — its own header states
    STAGING, no run performed), `sweep.env` (W16 config), `check_config.py`.
  - Checker package: `checker/` (`__main__.py`, `report.py`, `series.py`,
    `rung_tracker.py`, `crit_flat_rise.py`, `crit_shed_return.py`) plus
    `checker/selfcheck/` fixtures + expected outputs and `__pycache__/*.pyc`
    (bytecode from the checker's CPU selfcheck — the only execution MC9 staging
    has done; no engine, no sampler, no GPU).
  - A local-VM mirror of one deliverable exists at
    `hidden_files/mc9/W5_METRIC_AND_CRITERIA_SPEC.md` (goal hidden_files, not on
    purpleraider's repo trees).
- NOT yet on disk (staging gaps, by design): `fixtures/` + `fixtures/manifest.tsv`
  (W6/W7 work; `m5-sweep.sh` preflight hard-fails without them), `runs/` (created
  only by a real run). No MC9 branch exists on fork (see (b)).

### Worktrees MC9 added: NONE

`git worktree list` on the shared repo (identical from gufo-dev, gufo-q4-060 and
gufo-mc10-integration — all worktrees of ONE repo, main worktree = gufo-dev) was
grepped for campaign entries. Present campaign worktrees belong to OTHER crews:
`gufo-m1-evict` (MC1), `gufo-mc3-m3*` ×5 (MC3), `gufo-mc4-w10…w17` ×7 (MC4),
`gufo-mc5-ladder` (MC5), `gufo-mc10-integration` (MC10). There is NO mc9 worktree
and NO mc9 branch. (Caution for readers: `~/src/gufo-c9-w*` are the OLD C9 crew's
worktrees from the earlier campaign, not MC9.)

### Zero writes to protected trees — verified from disk this session

| Tree | Evidence | Verdict |
|---|---|---|
| `~/src/gufo-q4-060` (halted Qwen4 soak worktree) | branch `yrsa/q4-060-long-context-soak`, HEAD `3a6dc45ba8d7fcdeef346e282c11b759af772223` (unchanged banked verdict commit per MC9-W1 §1), `git status --porcelain` = 0 lines | ZERO writes (tracked or untracked) |
| `~/src/gufo-q4-059` (halted Qwen4) | HEAD `eb065a86…`, status = 0 lines | ZERO writes |
| `~/src/gufo-dev` | HEAD `d16d8c06…` on `yrsa/our-gufo`; status = 2 untracked files only (`bench.done`, `bench_state.txt`), both mtime **2026-12-02 11:36** — 17 days before MC9 mustered | No MC9 writes; the 2 untracked files pre-date the campaign |
| Other crews' campaign worktrees (MC1/MC3/MC4/MC5/MC10) | MC9's only writes are inside the bench mc9/ tree above; MC9 holds no worktree and its harness resolves foreign paths read-only (sampler path resolution, W2 contract) | No MC9 writes (nothing in any worktree carries an mc9 provenance; mtimes in those trees are their own crews' — e.g. gufo-m1-evict 00:02, gufo-mc5-ladder 23:58) |
| Halted Gemma4 work | No gemma4 worktree appears in the campaign worktree set; MC9 staging never references gemma paths except W1 documenting soak145/146 as prior art | Untouched |
| Resident supervisor | `m5-sweep.sh` header + body: cleanup kills ONLY its own serve/sampler PIDs; no pkill/killall/systemctl anywhere in the file | Never touched |

Neighbour impact summary: MC9 staging is a bench-side island. Its only coupling to
neighbours is READ contracts (sampler CSV, engine log lines, fixture manifest) —
zero shared files, zero shared branches, zero lock contention so far (the harness
takes `~/src/.gufo-sr-gpu.lock` only during a real run, one flock for the whole sweep).

---

## (b) Fork repo identity — which checkout is canonical, remote for ls-remote

- The repo is ONE git repository with many worktrees. Main worktree:
  `~/src/gufo-dev` — a REAL `.git` directory. Every other checkout checked
  (gufo-q4-060, gufo-mc10-integration, gufo-m1-evict, …) has a `.git` FILE
  (worktree pointer into gufo-dev's `.git/worktrees/`).
- W1's finding confirmed: `gufo-dev` itself sits on branch `yrsa/our-gufo`,
  HEAD `d16d8c06fd69a4a674eb19e1ea63b34022cc9be0` — it is NOT a main checkout
  and must never be treated as the integration base.
- Remote (identical in every checkout): `fork` =
  `https://github.com/hrabanazviking/RuneForgeAI-Ugla.git` (fetch+push).
  A second remote `gemma4-ext` (gemma4-gufo-extension) exists — out of scope,
  never push there for this campaign. NEVER push to origin/upstream (gufo-org).
- Canonical-for-integration checkout: **`~/src/gufo-mc10-integration`**,
  branch `mc10/integration`, HEAD `f8f66f7aab00c0ee6f784082bd30a8d5d289266e`,
  status clean (0 lines). It is the only checkout sitting exactly at fork main.
- ls-remote verification (run this session from gufo-mc10-integration):
  `git ls-remote fork HEAD refs/heads/main` → both
  `f8f66f7aab00c0ee6f784082bd30a8d5d289266e` — matches the swarm-state muster
  head and MC10's ledger verification of 2026-12-18 23:53 EST.
- `ls-remote --heads fork` grepped for campaign branches this session: NO
  m1/m2/m3/mc* memory-campaign branch exists on fork yet (only pre-campaign
  `yrsa/f16-124-memory-pressure` and `yrsa/f16-127-memory-battery` matched
  'memory'). All crew work is still worktree-local. MC10's ledger rows remain
  `waiting` — accurate as of this recon.

---

## (c) Where the M5 harness should live at integration time

Recommendation: **split by kind — the sweep driver + fixtures stay bench tooling;
the checker is the only piece with a repo case, and even it should land in
`tools/` (not `tests/`) if it lands at all. Nothing goes in the repo before M5
passes on the integrated main.**

Argument from where things live today (all verified on disk):

1. **Soak/proof drivers live in the bench tree, not the repo.** The Q4-060 soak's
   battery logs live in `~/src/gufo-f16-bench/qwen4/…`; the serve-path soak family
   (soak145/soak146) lives as bench dirs in `~/src/gufo-f16-bench/`. The one soak
   that IS in a repo — `tests/families/qwen/qwen4exp/long_context_soak_test.cpp`
   — is a ctest gate (engine-direct, labels hip/gpu), i.e. a unit/integration
   TEST with pass/fail asserts, not a multi-hour acceptance driver. M5's sweep
   (4 depths × UP/DOWN/IDLE serve lifetimes + sampler + verdict) is the former
   kind of thing.
2. **Campaign tooling precedent is `tools/`.** MC1's sampler — the closest sibling
   artifact — is being banked as repo-relative `tools/cache/evict-sampler.sh`
   (MC9-W2 contract; already present untracked at
   `gufo-m1-evict/tools/cache/evict-sampler.sh`, the ONLY file in tools/cache
   besides the pre-existing `fit_cost.py`). `tools/` already holds bench/,
   serving/, prof/ etc. If the checker (pure stdlib Python, deterministic,
   selfcheck fixtures included) is banked for reuse, `tools/` beside the sampler
   is its home — it is an analysis tool run against run artifacts, not a ctest.
3. **`tests/` is the wrong home for the harness.** tests/ mirrors src/ areas with
   CMake-registered executables (mem/, sched/, cache/, families/…). The sweep
   needs a live serve process, a model GGUF, the GPU flock and crash gates —
   registering it as a ctest would make ordinary battery runs try to run an
   acceptance soak. The CPU-testable parts already have homes via other crews
   (MC6-W12's battery map); M5's checker selfcheck is the only CPU piece and it
   travels with the checker.
4. **Run artifacts must stay out of the repo regardless:** `runs/<run-id>/`
   (CSVs, engine logs, manifests) belongs under the bench mc9/ tree, like every
   prior soak's evidence. Repo gets, at most: harness + checker + a results
   record — after the pass, via MC10.

So at integration: (i) MC10 records the integrated main hash; (ii) the harness
runs FROM the bench tree against a binary built from the integrated checkout
(see (d)); (iii) only after a PASS does MC10 decide banking of
`m5-sweep.sh` + `checker/` (proposed repo path `tools/memory-sweep/`, mirroring
the sampler's tools/ precedent) with the verdict record.

---

## (d) What MC9 needs from MC10 at integration

1. **The integrated M1–M4 main hash, recorded for run manifests.** Every M5 run
   manifest must carry the exact integrated-main commit the serve binary was
   built from. MC9 cannot invent this: MC10's ledger is the only authority
   (its "Integrated main head after merge" column). Ask: MC10 publishes the
   post-M4-merge main hash (full 40-char, ls-remote-verified) in the swarm
   state / MC10 ledger, and MC9 stamps it into `sweep.env`/manifest as
   `integrated_main_sha` before the first armed run. A sweep run on anything
   else does not count (MC10 ledger rule: M5 fires LAST, on integrated main only).
2. **Merge-order assumptions (binding, per MC10 ledger + MC5 §6 confirmation):**
   M1 → M2 → M3 → M4 as ONE step in sub-order **MC4 → MC5 → MC6** → M6 verdict
   files → M5 last. MC9's harness is written against the JOINT M4 surface, so a
   partial M4 (e.g. governor without KV policies) is not sweepable: no SHED/trim
   evidence could exist. MC9 needs MC10 to confirm the M4 three-crew green
   gate (own battery + neighbour suites, all three) before arming M5.
3. **The serve binary is built from the integrated tree, AFTER the M4 merge:**
   - Build point: once MC10 verifies the M4 merge on fork main, the harness's
     `GUFO_BIN` is built from the integrated checkout (`gufo-mc10-integration`
     updated to the recorded hash, or a fresh MC10-provided checkout at that
     hash) — never from a crew worktree, never from gufo-dev (wrong branch).
   - Build road: nix dev shell only (campaign rule; precedent in MC9-W1 §:
     `nix develop --command bash -c 'cmake --preset …; cmake --build …'`),
     target = the serve binary (`gufo serve llm` entry).
   - Flock discipline: the build is GPU-linked, so it runs under
     `flock ~/src/.gufo-sr-gpu.lock` (same lock the sweep itself holds for its
     whole duration, and the same lock every heavy step box-wide uses), and
     only when the crash gates pass: up ≥30 min, calm load, MemAvailable
     >100 GiB. Build and sweep never overlap; the binary is built ONCE,
     its path + the tree hash recorded in sweep.env/manifest, then the sweep
     runs against that frozen binary.
   - `sweep.env` today carries GUFO_BIN as a config key (W16); at integration
     MC9 re-points it (and EVICT_SAMPLER — see register) at the integrated
     tree's paths and re-runs `check_config.py` + the checker selfcheck
     before arming.

---

## Cross-crew dependency register

State sources: swarm state file (read in full this session) + purpleraider disk.
"Fallback" = what MC9 staging already carries so a missing dependency degrades
to INCONCLUSIVE, never to a false PASS (MC9-W5 spec §3.3/§10 discipline).

### MC1 — M1 sampler (`evict-sampler.sh`)
- **Current state (disk):** worktree `~/src/gufo-m1-evict`, branch
  `yrsa/m1-evict-sampler`, HEAD = fork main `f8f66f7a`; the sampler EXISTS as
  one untracked file `tools/cache/evict-sampler.sh` (status: 1 untracked line).
  NOT banked: `ls-remote --heads fork` shows no m1 branch (also W2's earlier
  check). Proof CSV from a real 262k run: not yet reported in swarm state.
- **MC9 needs:** the banked sampler at repo-relative `tools/cache/evict-sampler.sh`
  on the integrated main, emitting Vince §1 columns at 1 Hz with
  `# evict-sampler start/stop` markers (W2 contract resolution order:
  $EVICT_SAMPLER → MC1 worktree path → integrated-main tools/cache path).
- **Fallback carried:** `sweep.env` leaves EVICT_SAMPLER unresolved and
  `m5-sweep.sh` preflight HARD-FAILS until the resolved path exists; the
  checker treats a missing/unavailable primary column as INCONCLUSIVE.
  Deeper problem (MC1-W2, via W5 spec §0): on kernel 7.3.0-15-generic NONE of
  the ten specced KFD/SVM counters exist — see MC8 row.

### MC4 — M4 governor core (rung spelling + governor log line)
- **Current state:** contract posted (swarm state MC4 section, 23:51 EST):
  `enum class PressureRung { kNormal, kWatch, kShed1, kShed2 }`,
  `HeadroomSnapshot`, transition line
  `event=pressure_rung from=… to=… used_frac=… psi_some=…`. Worktrees exist
  (w10–w17, all at f8f66f7a, impl in flight, no branches on fork). W8 joint
  interface design landed (hidden_files/mc4-recon/): ONE snapshot type in new
  header `src/mem/pressure_contract.hpp`, cadence config default 250 ms,
  downward dwell default 3000 ms. ZERO governor lines exist in today's tree
  (MC9-W3 §1: zero hits for pressure_rung/PressureGovernor/SHED_1/SHED_2).
- **MC9 needs:** the FROZEN log spelling. W3 §2.2 flags the trap: the checker
  parses rung tokens `NORMAL|WATCH|SHED_1|SHED_2` (MC5/Vince spelling); if the
  emitted line carries the C++ enum spelling (`kShed1`…) the parser will NOT
  match. Also needed: `event=state_wait_bound_exceeded` (pause-wait) and the
  usage formula frozen (MC6 Q2/G2: three definitions in circulation;
  W5-R9 needs MC4 to confirm usage = mem_info_gtt_used/T identity).
- **Fallback carried:** W3 contract + W5 spec §6.1: no parseable transition
  lines ⇒ criterion (e) INCONCLUSIVE (reason NO_TRANSITION_LOG); the manifest
  may record a different transition format BEFORE the run — the checker never
  pattern-guesses.

### MC5 — M4 ladder rungs (caps log lines)
- **Current state:** interface proposal posted (swarm state MC5 section);
  worktree `~/src/gufo-mc5-ladder`, branch `yrsa/mc5-ladder-rungs`, HEAD
  `ecd9f054` (advanced past base — the only M4 worktree that has), not on fork.
  W5/W6 design + W6 interface contract on disk (hidden_files/mc5/).
- **Caps log lines — expected: NONE (confirmed as MC9's working assumption).**
  Neither MC5's proposal nor the joint contracts assign MC5 its own cap event
  lines that M5 must parse; the shared vocabulary (MC6-W10 §6, the most
  complete table) lists `pass_width_cap` / `micro_batch_cap` event names, but
  W5's criteria judge caps only INDIRECTLY: SHED_1/SHED_2 entry+exit via
  `pressure_rung` lines corroborated by sampler usage (§6.2), in
  caps → shed → trim order. If MC5/MC4 do emit cap lines, they are bonus
  corroboration, not a criterion input.
- **MC9 needs:** MC5's countersign on the joint contract points that touch the
  checker: rung publication on every evaluation, one actuation slot per turn,
  caps-absolute representation (MC6 Q5 — W6's optional<uint32_t> vs W10's
  uint32_t/0-sentinel still unsigned), and the rung state-machine ownership
  split (MC5 owns LadderEvaluator logic, MC4 runs/publishes it).
- **Fallback carried:** checker keys on rung transitions + sampler only;
  unresolvable contract divergence leaves (e) INCONCLUSIVE, never guessed.

### MC6 — M4 KV policies (shed / trim / dtype log formats)
- **Current state:** NO MC6 section header of its own in the swarm state as a
  standalone crew section — BUT the substance is posted: the W10 interface
  contract summary + the MC6 liaison (W18, with Q1–Q10) are in the state file,
  and the full designs are on disk (hidden_files/mc6/W01–W18). Log formats
  MC9 will consume, per W10 §6 + W08/W09 designs: `event=kv_shed` per executed
  shed step (W08: exactly one line per step, zero-byte steps included),
  `event=context_trim …` + `context_trim_refused` (W09 §7.1 shape:
  `event=context_trim session=… request=… rung=SHED_2 …`),
  `dtype_admission` / `dtype_admission_refused`. DIALECT RISK (W18-C/Q9):
  W10 tables `context_trim` while W05's tree evidence says house form is
  `context_trimmed`; three event dialects already exist across drafts and
  the vocabulary has NO named owner yet. Also binding from MC6's surveys:
  q8_0/q4_0 KV storage does not exist yet (kernel program unassigned to any
  crew), and in-session prefix shed is not expressible in the current layout
  (M4 shed scope = whole idle sessions, fixed-step) — M5's expectations must
  be set to the SHED scope MC6 actually banks, not the original mandate text.
- **MC9 needs:** (1) the frozen event vocabulary with a named owner (W18 Q9);
  (2) `trim_log_pattern` — the exact substring for a completed trim, recorded
  BEFORE the run (W5 spec §1 item 3: the spec deliberately supplies NO
  default); (3) confirmation of the shed event name (`kv_shed` per W08 vs
  `kv_shed_step` per W10 §6 — they differ).
- **Fallback carried:** without a recorded trim pattern, criterion (f) is
  INCONCLUSIVE by construction (W5 §1/§7); without any trim line in the
  waydown run it is FAIL (NO_TRIM_LOGGED) only when the pattern WAS recorded
  — the distinction is deliberate and already coded in the spec.

### MC8 — kernel/driver evidence (counter source R2, ratifications R1–R9)
- **Current state:** NO MC8 section has been posted in the swarm state file
  as of this recon (sections present: MC4, MC5, MC10, MC6-W10, MC6-W18, MC2,
  MC3, MC6, MA4→MC7). MC10's watch files (hidden_files/MC10_KERNEL_CHECK.md,
  MC10_M5_HANDOFF.md) already frame the handoff in W5's terms, but no MC8
  ratification is recorded anywhere MC9 can read.
- **MC9 needs:** ratification of W5 spec §9 items R1–R9, above all **R2**:
  MC1-W2 proved none of the specced counters (incl. the primary
  `kfd_svm_range_restore_work`) exist on kernel 7.3.0-15-generic — no file,
  no tracepoint among 2,545 available_events. MC8 must state BEFORE the M5
  runs which source the primary counter comes from on the run kernel, or
  ratify that M5 runs knowing primary-based criteria return INCONCLUSIVE.
  Also R3 (THRASH binding to the primary column), R9 (usage column, jointly
  with MC4), R1/R4 (counter semantics + cross-check divergence bounds),
  R5–R8 (500k shape, direct-descent rule, one-sided return band, §8 defaults).
- **Fallback carried:** the checker refuses verdicts from unratified defaults
  unless labelled UNRATIFIED_PARAMETERS throughout (W5 §8); a fully
  unavailable primary ⇒ INCONCLUSIVE (PRIMARY_UNAVAILABLE), substitution
  after seeing data is forbidden (§3.3). M5 stays open — honestly — until
  MC8 rules.

---

## MC10 HANDOFF — exact asks

1. Publish the integrated M1–M4 main hash (full 40-char, ls-remote-verified
   against `fork`) in the MC10 ledger + swarm state the moment the M4 merge
   lands; MC9 stamps it as `integrated_main_sha` in every M5 run manifest.
2. Confirm in the ledger when M4 is integrated as ONE step (sub-order
   MC4 → MC5 → MC6) with all three crews green on own battery + neighbour
   suites — that confirmation is MC9's arming signal; no partial-M4 sweep.
3. Provide (or name) the integrated checkout at that hash from which the
   serve binary is built (expected: `~/src/gufo-mc10-integration` advanced
   to the recorded hash); MC9 builds `GUFO_BIN` there, in the nix dev shell,
   under `flock ~/src/.gufo-sr-gpu.lock`, crash gates checked, exactly once,
   and records binary path + tree hash in sweep.env before any run.
4. Confirm MC1's sampler is banked on the integrated main at
   `tools/cache/evict-sampler.sh` (branch merged, ls-remote-verified) —
   MC9's preflight resolves EVICT_SAMPLER to that path and hard-fails
   without it.
5. Freeze ONE M4 interface contract (MC4+MC5+MC6 signatures): single snapshot
   name, single usage_bytes formula (MC6 G2), cadence, caps representation,
   actuation arbiter — MC9's checker is written against the frozen text, not
   against any single crew's draft.
6. Freeze the event-log vocabulary under a named owner (MC6-W18 Q9), and
   confirm to MC9 in writing: the exact `pressure_rung` line with rung tokens
   spelled `NORMAL|WATCH|SHED_1|SHED_2` (NOT the C++ `kShed1` spelling), the
   shed event name (`kv_shed` vs `kv_shed_step`), and the trim event name
   (`context_trim` vs `context_trimmed`).
7. Obtain MC6's `trim_log_pattern` (exact substring, pre-run) and MC4's
   shutdown-line pattern set, and record both in the sweep manifest material
   before the first armed run; without them criteria (e)/(f) are
   INCONCLUSIVE by design.
8. Route MC8's R1–R9 ratifications (W5 spec §9) — R2 (counter source on the
   run kernel) before any M5 run is scheduled; if R2 ratifies the
   unavailable-primary road, record that M5's expected outcome is
   INCONCLUSIVE-on-primary so nobody reads it as a sweep failure.
9. Keep the M5 ledger row `waiting` until asks 1–8 land; when they do, flip
   it to armed in the ledger — MC9 runs only on that signal, holds the GPU
   flock for the whole sweep, and returns verdict + run dirs
   (`~/src/gufo-f16-bench/memory-campaign/mc9/runs/<run-id>/`) to MC10 for
   the banking record.
10. After a PASS, decide the harness's permanent home with MC9 (proposal in
    §(c): driver+fixtures stay bench-side; `m5-sweep.sh` + `checker/` bank
    to `tools/memory-sweep/` on fork main via MC10's push discipline —
    explicit refspec, ls-remote verified).

— W17, MC9 crew, 2026-12-19. Staging documentation only; M5 remains unrun
and unproven until the asks above land.
