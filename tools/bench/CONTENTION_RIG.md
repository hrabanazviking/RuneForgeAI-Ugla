# Contention-control rig (F16-010)

The campaign's standard bench wrapper for A/B comparisons: alternating
runs with untouched-type control rows interleaved, min-of-medians
verdict math, and a machine-readable verdict. Design + gate evidence:
`docs/internal/contention-rig-protocol.md` and the F16-010 record.

## Entry point

```sh
tools/bench/run_contention_rig.sh BIN_A BIN_B MODEL OUTDIR [rig args...]
```

The runner holds the GPU flock (`~/src/.gufo-sr-gpu.lock`), verifies
the resident supervisor pid before and after, and prints MemAvailable.
Extra rig args go to `contention_rig.py` (`--depth`, `--gen`, `--reps`,
`--label-a/--label-b`, `--control-bin`, `--control-model`,
`--extra-bench-arg`).

## What it runs

One discarded warm-up run first (absorbs the first-runs clock
ramp), then schedule `A C B A B C A B A C B A` — 9 alternating A/B bench runs
(5 A, 4 B) with a control row after every 3 A/B runs. Each run is one
`gufo bench` invocation stating depth, prompt construction (the bench deterministic prompt stream),
gufo bench stream), generation length, and warm state per the
F16-004 depth protocol.

## Verdict

`OUTDIR/verdict.json`: per-run tg rows, group medians and spreads,
headline ratio (median B / median A), per-block ratios and the
min-of-medians ratio, control drift (last/first control row), and the
verdict flag. Control drift beyond ±3% marks the session
`CONTENTION_SUSPECT` and withholds the A/B verdict. Exit codes:
0 = verdict produced, 2 = contention suspect, 3 = a bench run failed.
