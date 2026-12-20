# W2 — M5 Harness Sampler Contract (MC9)

Author: MC9-W2, 2026-12-18 ~23:55 EST. Status: STAGING contract for the M5
acceptance sweep (32k/128k/262k/500k). Written against Vince's sampler spec
section 1 (`UGLA_MEMORY_VINCE_SAMPLER_AND_LADDER_2026-12-18.md`). Light recon
only: no sampler run, no engine run, no build was performed for this document.

## 0. MC1 script state — verified 2026-12-18 ~23:55 EST (purpleraider)

**`evict-sampler.sh` has NOT landed yet.** Verified from disk on purpleraider:

- `~/src/gufo-f16-bench/memory-campaign/` did not exist before this file
  (created by MC9 for this deliverable; it contained no mc1/ staging).
- `find ~/src/gufo-f16-bench ~/src/gufo-dev -maxdepth 4 -name '*evict-sampler*'`
  returned nothing (only unrelated older samplers: `sampler137`,
  `thermal153/sampler153.py`, pid files).
- MC1's planned worktree `~/src/gufo-m1-evict` does not exist, and
  `git ls-remote fork refs/heads/yrsa/m1-evict-sampler` returns empty —
  the M1 branch is not on the fork yet. MC10's ledger (swarm state file,
  2026-12-18 23:53 EST) likewise records M1 as `waiting`, no branch.
- MC1's own recon (VM hidden_files/m1/W4_repo_tooling.md, W5) plans the
  banked path as repo-relative **`tools/cache/evict-sampler.sh`** in the
  M1 worktree (absolute: `/home/volmarr/src/gufo-m1-evict/tools/cache/evict-sampler.sh`
  once that worktree exists), branch `yrsa/m1-evict-sampler`, with raw proof
  CSVs under `~/src/gufo-f16-bench/m1-evict-sampler/`.

**Therefore this contract is written against Vince's spec, not against a
landed script.** The harness MUST resolve the sampler path at run time
(§1) and MUST fail staging validation — not the sweep — if the path is
absent when M5 is armed. When MC1 banks the script, MC9 re-verifies the
path and the header/usage block against §2–§5 and amends this file.

## 1. Invocation

Spec usage (verbatim from Vince):

```
sudo ./evict-sampler.sh -o "knee-$C.csv" &
# run the load, then kill %1
```

Harness form (M5, per fixture run):

```
SAMPLER="${EVICT_SAMPLER:-}"          # resolved, never hard-coded in the harness
# resolution order: $EVICT_SAMPLER env -> banked path
#   /home/volmarr/src/gufo-m1-evict/tools/cache/evict-sampler.sh (once MC1 banks it)
#   -> repo tools/cache/evict-sampler.sh on the integrated main checkout
OUTDIR=~/src/gufo-f16-bench/memory-campaign/mc9/runs/<run-id>
CSV="$OUTDIR/sampler-<fixture>-<run-id>.csv"     # e.g. sampler-262k-20261219T001500Z.csv
sudo "$SAMPLER" -o "$CSV" > "$OUTDIR/sampler-<fixture>-<run-id>.stdout.log" 2>&1 &
SAMPLER_PID=$!
```

Rules:
- One sampler instance per fixture run; never shared across fixtures,
  never two concurrent instances (the sampler is read-only, but duplicate
  1 Hz writers would corrupt the time-join).
- The harness holds the sampler under the box-wide GPU flock discipline
  for the whole fixture run (`~/src/.gufo-sr-gpu.lock`) — the sampler
  starts inside the lock, after the engine, and stops before the lock is
  released. Sampler start/stop never acquires the lock itself.
- `sudo` is required by the spec usage (KFD/debug counters); the harness
  does not add or remove privilege flags beyond the spec.
- Output naming is fixed: `sampler-<fixture>-<run-id>.csv` beside the
  engine log `engine-<fixture>-<run-id>.log` in the same run directory,
  so a run directory is self-joining. `<fixture>` ∈ {32k,128k,262k,500k};
  `<run-id>` is the harness run id (UTC, `YYYYMMDDTHHMMSSZ`).

## 2. Start / stop detection — the markers

Per spec, the sampler prints on **stdout**:

- `# evict-sampler start` on start
- `# evict-sampler stop` on exit (trap)

Contract:
- The harness redirects sampler stdout to
  `sampler-<fixture>-<run-id>.stdout.log` in the run directory (above).
- **Started** = the start marker line is present in that stdout log. The
  harness polls the log for the marker (bounded wait, ~10 s) before
  launching the engine load; if the marker never appears, the fixture run
  is aborted as a harness failure — never silently run unsampled.
- **Stopped** = the harness sends `kill -INT $SAMPLER_PID` after the
  engine load ends (spec: "run the load, then kill %1"; MC1's proof-run
  design likewise specifies `kill -INT` so the trap fires), then waits
  for the process to exit and for the `# evict-sampler stop` marker to
  appear in the stdout log. Only then is the CSV considered closed.
- If the stop marker is missing after a bounded wait (~10 s), the harness
  escalates INT -> TERM, records `sampler_stop=unconfirmed` in the run
  manifest, and flags the CSV as possibly truncated at the tail; the run
  is still analysable up to the last complete CSV line (see §4) but the
  manifest flag must survive into the M5 report.
- Marker lines are comments, not CSV rows: any consumer must skip lines
  beginning with `#` wherever they appear (stdout log, and defensively
  inside the CSV file itself).

## 3. Joining sampler CSV to engine logs on time

- The CSV's first column is `ts`. The sampler is 1 Hz: one row per
  second. Per spec, `*_per_s` columns are per-interval deltas over that
  second; all other columns are absolute samples at that second.
- The join key is wall-clock time. Both the sampler host clock and the
  engine log timestamps come from the same box (purpleraider) in M5 — no
  cross-machine join is permitted by this contract. The harness records
  in the run manifest: sampler start-marker wall time, engine start wall
  time, engine stop wall time, sampler stop-marker wall time (all read
  from the respective logs / `date -Ins` at each transition).
- Alignment rule: a CSV row belongs to the run window iff
  `start_marker_ts <= ts <= stop_marker_ts`. Rows outside the window
  (sampler warm-up / drain) are excluded from ladder analysis but kept
  in the file. Engine events (rung transitions, admissions, sheds) are
  matched to the CSV row whose interval contains the event timestamp
  (floor to the row's `ts`); an event in the final partial second after
  the last row is attributed to the last row and flagged `partial=1`.
- Resolution honesty: the join is 1-second granular. Sub-second claims
  (e.g. exact THRASH onset) are NOT supported by this contract; ladder
  triggers defined over windows (THRASH >= 50/s for 5 s; EVICT_FAULT >= 3
  in 10 s) are evaluated over consecutive CSV rows, per spec section 2.
- Column set (spec, verbatim order): `ts, mem_info_gtt_used,
  mem_info_vis_used, mem_info_gtt_total, mem_info_vis_total,
  evict_count_per_s, restore_count_per_s, restore_pages_per_s,
  evict_pages_per_s, minor_faults_per_s, major_faults_per_s,
  gpu_busy_pct, vram_used, vram_total, pss_kb, gtt_used_per_s,
  vis_used_per_s, rss_kb, anon_kb, anon_hugepages_kb,
  restore_calls_per_s, evict_calls_per_s, thp_anon_kb, thp_shmem_kb,
  kfd_svm_range_count, kfd_svm_restore_calls_per_s,
  kfd_svm_evict_calls_per_s, gpu_busy_percent,
  kfd_svm_range_restore_work, amdgpu_gem_userptr_count,
  amdgpu_gem_userptr_bytes, kfd_svm_range_restore_work_per_s`.
  Note the spec lists both `gpu_busy_pct` and `gpu_busy_percent`; the
  harness treats them as distinct columns exactly as named and does not
  merge or rename either. Consumers must select columns by header name,
  never by position.

## 4. Degradation — "unavailable" columns

Spec rule (verbatim intent): missing counters emit `"unavailable"`
rather than aborting — a missing tracepoint must never cost the run.
The harness mirrors that philosophy:

- **Per-cell, not per-run.** `"unavailable"` is a per-column, per-row
  value. A row or column reading `unavailable` never aborts parsing,
  never invalidates other columns, and never fails the fixture run.
- Parsers must treat `unavailable` as NULL/missing (not 0, not an error
  string to propagate into arithmetic). Delta columns (`*_per_s`) that
  are `unavailable` contribute no sample to rate windows.
- **Ladder-input degradation (binding for M5 analysis):**
  - If `restore_count_per_s` / `restore_pages_per_s` are `unavailable`
    for a row, the THRASH trigger (>= 50/s for 5 s) is *not evaluable*
    over any window containing that row; the window is marked
    `thrash=evaluable:no` in the analysis, never assumed quiet.
  - If the evict-fault inputs are `unavailable`, EVICT_FAULT is
    likewise `evaluable:no` for the affected window.
  - Usage-based triggers (fractions of T from `mem_info_gtt_used` /
    totals) remain evaluable when only fault/restore counters are
    missing — this matches MC5's proposal: missing counters degrade to
    usage-only triggers, never abort.
  - If `mem_info_gtt_used` itself is `unavailable` for > 5 consecutive
    rows, the run's ladder verdict is `indeterminate` (recorded, not
    failed): the sweep banks the CSV and the gap, per never-block.
- **Completeness accounting.** The run manifest records, per column,
  the count of `unavailable` cells and total rows, so the M5 report can
  state sampler coverage numerically. A column unavailable for the
  entire run is reported by name in the manifest (e.g. a counter the
  current kernel does not expose) — expected on some KFD/SVM counters,
  not treated as a sampler defect by itself.
- A CSV with a header but zero data rows, or no start marker, is the
  only sampler-side condition that fails a fixture run outright
  (nothing was sampled; there is nothing to degrade to).

## 5. What the harness never does

- Never edits, filters, or rewrites the sampler CSV in place; analysis
  works on copies. The raw CSV + stdout log are the run's evidence.
- Never starts the sampler outside a fixture run for M5 purposes, and
  never runs it during staging (this contract was written with zero
  sampler executions).
- Never assumes the script path from §0 is final: at M5 arm time the
  harness re-checks the banked location on the integrated main and this
  contract is amended with the verified path before the first sweep run.

## Sources

- Vince spec section 1: goal files/UGLA_MEMORY_VINCE_SAMPLER_AND_LADDER_2026-12-18.md
- Swarm state / MC10 ledger: goal hidden_files/UGLA_MEMORY_SWARM_STATE.md (2026-12-18 23:53 EST)
- MC1 recon: goal hidden_files/m1/W4_repo_tooling.md, W5_proof_run_design.md
- Live checks on purpleraider (homelink-775910), 2026-12-18 ~23:55 EST: directory
  listings, find for evict-sampler*, worktree list, ls-remote for yrsa/m1-evict-sampler (empty).
