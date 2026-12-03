# Contention-control rig protocol (F16-010)

Phase 0 of the Gufo F16 speed + robustness roadmap. Base:
`yrsa/our-gufo` @ 1266de51. This protocol governs every A/B speed
comparison produced by the campaign's bench wrapper from this slice
on (first consumer: the F16-012 baseline table). It extends the
F16-004 depth protocol: every number the rig emits already carries
depth, prompt construction, generation length, and warm/cold state.

## Why

A single bench run, or a block of A runs followed by a block of B
runs, cannot separate a real change from machine drift: thermals,
a neighbour process, or memory pressure move tg by more than the
effects being hunted. The closed campaign's depth-0 artifact
(F16-004) was one such manufactured contrast. This rig manufactures
none: A and B interleave so drift lands on both sides, and
untouched-type control rows measure the drift itself.

## The rig

`tools/bench/contention_rig.py`, driven by
`tools/bench/run_contention_rig.sh` (GPU flock held for the whole
session; resident supervisor pid verified before and after;
MemAvailable printed).

Schedule (fixed): one discarded warm-up run (W, A binary + AB
model; absorbs the first-runs clock ramp found in F16-010's
null-run1), then `A C B A B C A B A C B A`

- 9 A/B runs alternating strictly, A first and last (5 A, 4 B).
- 3 control rows (C), one after every 3 A/B runs. A control row runs
  the control binary on the control model — defaults: the A binary
  on the same model. For a change that touches one model type, the
  control should be a type the change does not touch
  (`--control-model`), so control movement can only be machine
  movement.
- Each run is one `gufo bench -d <depth> -n <gen> -r <reps>`
  invocation; the recorded value is the bench table's tg mean for
  the stated depth and generation length. Construction is the
  bench deterministic prompt stream (driver-defined); state is warm (load and warmup
  excluded from tg timing by the bench itself).

## Verdict math (min-of-medians)

- Group medians over per-run tg values; headline
  `ratio = median_B / median_A`.
- Block ratios: the 9 A/B runs split into 3 consecutive blocks of 3;
  per block `median_B / median_A`; `min_of_medians_ratio` is the
  minimum block ratio — the conservative headline.
- Spread per group: `(max - min) / median`.
- Control drift: `last control tg / first control tg`. Beyond
  ±3% the session is `CONTENTION_SUSPECT` and the A/B verdict is
  withheld, whatever A/B show.
- A no-change comparison (binary vs itself) is expected at ratio
  0.99–1.03. The rig reports numbers only; it never adjusts anything
  to land in the band. A null outside the band is a rig defect or a
  machine-contention finding and is filed as such.

## Output contract

`verdict.json` in the run's output directory: schedule, the four
F16-004 state fields, both binaries' and models' paths + sha256,
every per-run row (tg, wall time, log path), group medians/spreads,
headline ratio, block ratios, min-of-medians ratio, control drift,
null-band membership, and the verdict flag. Raw bench logs are kept
beside it, one file per run. Exit codes: 0 verdict produced,
2 contention suspect, 3 a bench run failed (no verdict faked).
