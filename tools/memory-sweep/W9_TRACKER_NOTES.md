# W9 — Rung-Timeline Tracker Notes (MC9, M5 acceptance-sweep staging)

Author: MC9-W9, 2026-12-19. LIGHT staging work only: code + synthetic-
fixture self-check. No engine runs, no builds, no GPU work.

## Deliverable

`checker/rung_tracker.py` (Python 3, stdlib only). Usage:
`python3 rung_tracker.py <run_dir> [--out-dir DIR]`
Inputs: one run directory holding a sampler CSV + engine log + manifest
(W2/W3 layout; files located via manifest `sampler_csv`/`engine_log`
fields, else discovered: first `*.csv`, `engine-*.log`). Outputs written
into the run dir (or --out-dir): `timeline.tsv` + `timeline.json` with
sampler rows + usage fractions, logged transitions, dwell intervals,
the entry/exit event table, and unlogged-crossing flags.

## Design

- Evidence tool only: the header/docstring states it, and the program
  contains no verdict logic and emits no verdict fields (verified: no
  PASS/FAIL strings in either self-check output). Verdicts belong to the
  criteria modules.
- Budget: CAP is read from the manifest (`cap_C_bytes`; aliases CAP /
  cap_bytes / cap / C accepted), never hard-coded. R = max(0.12*C, 6 GiB),
  T = C - R, U = mem_info_gtt_used / T per sampler row. Missing CAP ->
  global flag CAP_UNAVAILABLE and usage fractions are null, not invented.
- Manifests: JSON, or simple key=value / key: value text (W2/W3 .txt form).
- Sampler: columns selected by header name, `#` comment lines skipped,
  per W2. `unavailable` (and empty/non-numeric/negative/NaN/Inf) is
  missing data per W2 section 4 and W5 section 3.1: never 0, never an
  abort; per-column unavailable counts are reported in timeline.json.
- Log: W3 Logger prefix `YYYY-MM-DD HH:MM:SS` parsed as box local time;
  transition lines `event=pressure_rung from=.. to=.. used_frac=.. psi_some=..`.

## Join rules implemented (W5 spec section 6, esp. (e))

- JOIN_TOL_S = 2 s between log transitions and sampler rows.
- Entry (6.2): counts only with sampler corroboration in the join window
  (WATCH U>0.85 entry threshold 0.85, SHED_1 U>=0.92, SHED_2 U>=0.95);
  otherwise ENTRY_UNCORROBORATED, not counted.
- Exit (6.3): counts only if ALL of E1 (3 consecutive samples below the
  exit threshold 0.78/0.82/0.85 for WATCH/SHED_1/SHED_2, last joined to
  the transition, first after the paired entry), E2 (dwell >= 10 s),
  E3 (run-alive at +30 s: sampler still sampling AND a non-shutdown
  progress/token log line after that time), E4 (no sampler-stop / last-
  row / shutdown line / manifest t_run_end in the +30 s window).
  Termination cases are classified EXIT_BY_TERMINATION.
- Direct-descent rule (6.3/R6): a counted SHED_2->WATCH/NORMAL exit is
  recorded with direct_descent + shed1_occupied_on_way_down evidence,
  and sets shed1_exit_satisfied_by_direct_descent only when SHED_1 was
  never occupied on the way down after that SHED_2 entry.
- Never invent a transition: upward usage crossings of an entry
  threshold with no log transition within 2 s are reported as
  UNLOGGED_USAGE_CROSSING (verified by an ad-hoc /tmp variant of the
  clean fixture with the SHED_2 log lines removed: exactly 1 crossing).
- Pairing refinement found in self-check: a descent INTO a rung
  (e.g. SHED_2->SHED_1) is recorded as that rung's entry for pairing
  its later exit (E1/E2 pairing), per 6.3 most-recent-entry pairing.

## Spec sections honoured

W2 sections 1-4 (run-dir layout, CSV shape, time join, unavailable
discipline); W3 sections 2.1 + 3 (pressure_rung line, Logger timestamps,
capture layout); W5 section 1 (CAP/manifest, Vince formula), section
6.1 (usage fraction, transition line, 2 s join, run-alive evidence),
6.2 (entry corroboration), 6.3 E1-E4 + EXIT_BY_TERMINATION +
direct-descent rule.

## Rung-token spelling ambiguity (open item, W3 section 2.1)

MC4 names the C++ enum kNormal/kWatch/kShed1/kShed2 but the contracted
log spelling is NORMAL/WATCH/SHED_1/SHED_2. The tracker accepts BOTH
spellings, normalises internally to NORMAL/WATCH/SHED_1/SHED_2, and
records the exact spellings seen in timeline.json
(`rung_spellings_seen`, plus per-transition spelling_from/to in the
TSV). Ratification by MC4/MC5 is still owed before M5 arms; if only one
spelling is ratified, the other should be removed at that time.

## Self-check results (synthetic data — validates the TOOL only)

- run_clean (CAP=100 GiB in its manifest, T=94489280512 B): 141 sampler
  rows, 6 transitions, 3 entries ENTRY_CORROBORATED, 3 exits
  EXIT_COUNTED (E1-E4 all true), 0 unlogged crossings.
- run_exit_by_termination (k-spellings): SHED_2->WATCH classified
  EXIT_BY_TERMINATION with E3=false, E4=false and termination reasons
  [last_sampler_row_in_window, shutdown_log_line, manifest_t_run_end].
- Expected outputs banked in checker/selfcheck/expected_*/; generator
  banked as checker/selfcheck/make_fixtures.py. Synthetic data is NOT
  ladder evidence (see checker/selfcheck/README.md).

## Open items

1. MC4/MC5 rung-token spelling ratification (above).
2. THRASH / EVICT_FAULT entry corroboration (W5 6.2 alternatives): the
   tracker corroborates entries on usage only; THRASH (>=50/s for 5 s on
   the primary restore column) and EVICT_FAULT event counting are not
   evaluated — an entry corroborated only by those paths would be
   reported ENTRY_UNCORROBORATED. Awaiting the ratified primary column
   (W5 R2/R3) before adding them.
3. Shutdown-line pattern set and transition format are as contracted in
   W3/W5 6.1; if MC4 lands a different format, the manifest-recorded
   format must be wired in before M5 arms (tracker does not guess).
4. Manifest shape is flexible by design (JSON or key=value text); the
   final harness manifest format (W2/W3 .txt vs W5 JSON) should be
   pinned at M5 arm time.
