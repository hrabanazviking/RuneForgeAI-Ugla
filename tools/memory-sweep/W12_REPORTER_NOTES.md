# W12 — Verdict Reporter Notes (MC9, M5 acceptance-sweep staging)

Worker W12, MC9 crew. LIGHT staging work only: code + synthetic-fixture
self-check. No engine runs, no builds, no GPU work were done.

## Deliverables (verified from disk on purpleraider)

- `checker/report.py` — Python 3, standard library only. Compiles clean
  (`python3 -m py_compile`).
- `checker/selfcheck/{all_pass,one_fail,inconclusive_no_fail}.json` —
  synthetic fixtures, each labelled "tool validation only, not ladder
  evidence".
- `checker/selfcheck/out_<fixture>/{verdict.json,verdict.md}` — rendered
  outputs of the self-check runs.
- This file: `W12_REPORTER_NOTES.md` in the mc9 dir.

## Interface conformance

- Built against the W10 criterion-result interface as specified in the
  W12 brief: each criterion result is `{name, verdict, numbers, notes}`
  (optional `flags`, `reason`/`reasons`, `dependencies` are preserved if
  present). Verdict vocabulary: PASS / FAIL / INCONCLUSIVE /
  NOT_EVALUATED (unknown verdict strings are normalised to
  NOT_EVALUATED and the supplied value is kept as `verdict_as_supplied`).
- DEPENDENCY (not a blocker): at the time W12 started, W10's
  `W10_CHECKER_NOTES.md` and `checker/__main__.py` were NOT present in
  `~/src/gufo-f16-bench/memory-campaign/mc9/` (only W1–W4 recon notes
  were). The reporter was therefore built against the interface in the
  brief, exactly as instructed. When W10's checker lands, one
  conformance pass should confirm: (1) the field name for the criterion
  list in its assembled output (`criteria` and `criterion_results` are
  both accepted), (2) number-entry shape (scalar, or dict with `value`
  plus `run_id`/`file`/`segment`/`unit`/`source` — all accepted and
  preserved verbatim), (3) where config/manifests/timelines ride
  (embedded keys `config_snapshot`/`config`/`parameters`,
  `run_manifests`/`manifests`, `timelines` are accepted; separate
  `--config` / `--manifests` / `--timelines` JSON files override).
- Usage: `python3 checker/report.py RESULTS.json [--out-dir DIR]
  [--verdict-json P] [--verdict-md P] [--config F] [--manifests F]
  [--timelines F]`.

## What report.py does

- (a) `verdict.json` (schema `mc9.verdict/1`): per-criterion verdict with
  EVERY deciding number supplied and its source (run id, file, segment)
  preserved verbatim; the config snapshot (CAP, T, S and all parameter
  values) exactly as supplied; run manifests and timelines embedded
  verbatim; aggregated flags; the aggregation rule; and a
  `what_would_change` list.
- (b) `verdict.md`: headline overall verdict first, then a table
  (criterion, verdict, deciding numbers with sources), then a config
  snapshot section, then per-criterion evidence paragraphs, then a
  "What would change this verdict" section. That section is generated
  only from supplied data: non-PASS criteria and their reasons, ABSENT
  numbers, counters reported `unavailable`, CROSSCHECK_MISSING /
  UNRATIFIED flags, missing trim/log sources pending MC6 ratification
  (W5 spec §9), and the `yarn_serve=unverified` flag when present in
  the supplied run material (e.g. the 500k run).
- NO threshold logic: the reporter contains no criterion thresholds and
  recomputes nothing (no CAP/T/S derivation, no baseline, no medians).
  A number absent from a criterion result renders as the literal
  `ABSENT` in both outputs. Single source of truth remains the criteria
  modules + ratified config (W5 spec §8/§9: parameters are proposals
  until MC8 ratifies them).

## Aggregation rule (implemented, the only rule in this module)

From W5 spec §10, extended by the brief for NOT_EVALUATED:

- overall PASS only if every judged criterion PASSes;
- any FAIL -> overall FAIL;
- INCONCLUSIVE and/or NOT_EVALUATED with no FAIL -> overall
  INCONCLUSIVE (never PASS); an empty criterion list is INCONCLUSIVE.

## Self-check (tool validation only, not ladder evidence)

Run 2026-12-19 on purpleraider, synthetic fixtures only:

| Fixture | Expected overall | Rendered overall |
|---|---|---|
| all_pass.json (4 criteria, all PASS) | PASS | PASS |
| one_fail.json (PASS + FAIL) | FAIL | FAIL |
| inconclusive_no_fail.json (PASS + INCONCLUSIVE + NOT_EVALUATED, yarn_serve=unverified, primary unavailable, MC6-pending trim note) | INCONCLUSIVE | INCONCLUSIVE |

The inconclusive fixture's verdict.md was inspected: ABSENT appears for
the two number-less criteria, and the "what would change" section
carries the unavailable-counter, MC6/trim, unratified-parameters and
yarn_serve=unverified lines.

## Dependencies / open items

- W10 checker output shape — conformance pass owed when it lands (above).
- §9 ratification caveats (W5 spec): the spec is a PROPOSAL, not in
  force; MC8 must ratify R1–R9 (counter semantics, unavailable-primary
  road, THRASH binding, cross-check, 500k shape, direct descent,
  one-sided return band, all §8 defaults, usage column + MC4
  confirmation). The reporter echoes whatever config it is given and
  labels nothing ratified on its own.
- MC6 owns `trim_log_pattern`; MC4/MC5 own the transition-log format
  and shutdown-line patterns. Until supplied, dependent criteria are
  INCONCLUSIVE by the spec's construction, and the reporter surfaces
  that in "what would change this verdict" when the supplied results
  say so.
- No W9/W10/W11 files were written by W12.
