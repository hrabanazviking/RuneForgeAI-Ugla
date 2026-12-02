#!/usr/bin/env python3
"""F16-010 contention-control rig -- the campaign's standard bench wrapper.

Compares two gufo binaries (A vs B) on one fixture under the Aesir
verdict discipline: alternating runs with untouched-type control rows
interleaved, and a min-of-medians verdict. Built for the F16-012
baseline table; any later slice can reuse it unchanged.

Schedule (default: 1 discarded warm-up run, then 9 A/B runs +
3 control rows = 12 measured bench runs):

    A C B A B C A B A C B A

  - A/B runs alternate strictly (A first, A last: 5 A runs, 4 B runs),
    so slow machine drift lands on both sides near-equally.
  - One control row (C) is interleaved after every 3 A/B runs. A
    control row runs the CONTROL binary on the CONTROL model -- by
    default the A binary on the same model, i.e. a type the A/B
    change does not touch. If the control rows drift, the machine
    moved during the session and the A/B verdict is suspect.

Every run is one `gufo bench` invocation and states, per the F16-004
depth protocol: prompt depth (-d), prompt construction (the bench
driver's deterministic prompt stream -- raw synthetic token ids on
the Qwen driver, a fixed repeated sentence on the llama driver;
never a chat template), generation length (-n, the tg row), and
warm state. The rig always passes BOTH -p and -n: on the pinned
base, ParseBenchOptions clears n_prompts when only -n is given and
the llama bench driver then loops over an empty prompt list and
prints no rows at all (found by this slice, F16-010 record). The
llama driver also ignores -r; per-invocation tg is the unit either
way, and the rig's repetitions are its alternating runs.

Verdict math (min-of-medians):

  - median_A, median_B, median_C over the per-run tg values.
  - headline ratio = median_B / median_A.
  - Block medians: the A/B run sequence is split into 3 consecutive
    blocks (3 A/B runs each); per block, ratio_block =
    median_B(block) / median_A(block) (a block with a single B run
    uses that run). min_of_medians_ratio = min over blocks -- the
    conservative headline: B must win (or tie) in EVERY block, not
    just on average.
  - spread_X = (max_X - min_X) / median_X per group.
  - control_drift = last control tg / first control tg when >=2
    control rows exist. |drift - 1| > 0.03 flags CONTENTION_SUSPECT
    and the A/B verdict is withheld, however clean A/B look.
  - Null band: a self-vs-self (or no-change) comparison is expected
    at ratio 0.99-1.03. The rig reports the numbers; it never tunes
    anything to land inside the band.

Output: a JSON verdict file (machine-readable: per-run rows, group
medians, ratios, spreads, control drift, flags) plus the raw bench
log of every run kept beside it. Exit code 0 = verdict produced,
2 = contention suspect, 3 = a bench run failed (no verdict faked).

Usage:
  contention_rig.py --bin-a BIN --bin-b BIN --model GGUF \\
      --out DIR [--control-bin BIN] [--control-model GGUF] \\
      [--depth 0] [--gen 128] [--reps 3] [--label-a A] [--label-b B]

Run it through run_contention_rig.sh, which holds the GPU flock and
verifies the resident supervisor pid before and after.
"""
import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

SCHEDULE = ["A", "C", "B", "A", "B", "C", "A", "B", "A", "C", "B", "A"]
NULL_BAND = (0.99, 1.03)
CONTROL_DRIFT_LIMIT = 0.03

TG_ROW = re.compile(r"tg(\d+)[^|]*\|\s*([0-9]+(?:\.[0-9]+)?)\s*(?:\u00b1|\+/-)?\s*([0-9]+(?:\.[0-9]+)?)?")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_tg(log_text, gen):
    """Return (tg_mean, tg_spread) from a gufo bench table, or None.

    Matches the tg<gen> row in both row-name styles: the Qwen-style
    'tg128 @ d0' (with an optional +/- spread) and the llama-style
    'tg128 (d0)' (no spread printed). The caller pins one depth and
    one gen length, so exactly one tg row is expected; the last
    match wins if a log repeats the table.
    """
    found = None
    for line in log_text.splitlines():
        if "|" not in line:
            continue
        m = TG_ROW.search(line)
        if m and int(m.group(1)) == gen:
            spread = float(m.group(3)) if m.group(3) else None
            found = (float(m.group(2)), spread)
    return found


def run_bench(binary, model, depth, prompt_len, gen, reps, log_path, extra_args):
    cmd = [str(binary), "bench", "-m", str(model),
           "-d", str(depth), "-p", str(prompt_len),
           "-n", str(gen), "-r", str(reps)] + extra_args
    t0 = time.time()
    with open(log_path, "w") as log:
        log.write("[rig] cmd: " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    text = Path(log_path).read_text(errors="replace")
    parsed = parse_tg(text, gen)
    return proc.returncode, wall, parsed, cmd


def median(xs):
    return statistics.median(xs)


def spread(xs):
    med = median(xs)
    return (max(xs) - min(xs)) / med if med else None


def main():
    ap = argparse.ArgumentParser(description="F16-010 contention-control rig")
    ap.add_argument("--bin-a", required=True)
    ap.add_argument("--bin-b", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--control-bin", default=None,
                    help="default: --bin-a (the untouched side)")
    ap.add_argument("--control-model", default=None,
                    help="default: --model")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--depth", type=int, default=0)
    ap.add_argument("--prompt-len", type=int, default=512,
                    help="bench prompt length (-p); always passed, see docstring")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3,
                    help="repetitions inside each bench invocation (-r)")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--extra-bench-arg", action="append", default=[],
                    help="extra arg passed to every bench invocation (repeatable)")
    args = ap.parse_args()

    bin_a, bin_b = Path(args.bin_a), Path(args.bin_b)
    ctl_bin = Path(args.control_bin) if args.control_bin else bin_a
    model = Path(args.model)
    ctl_model = Path(args.control_model) if args.control_model else model
    for p in (bin_a, bin_b, ctl_bin, model, ctl_model):
        if not p.exists():
            print(f"[rig] missing file: {p}", file=sys.stderr)
            return 3
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    binaries = {"A": bin_a, "B": bin_b, "C": ctl_bin}
    models = {"A": model, "B": model, "C": ctl_model}
    labels = {"A": args.label_a, "B": args.label_b, "C": "control"}

    print("[rig] F16-010 contention-control rig")
    print(f"[rig] schedule: {' '.join(SCHEDULE)} "
          f"({SCHEDULE.count('A')} A, {SCHEDULE.count('B')} B, "
          f"{SCHEDULE.count('C')} control)")
    print(f"[rig] depth: d{args.depth} | prompt length: {args.prompt_len} | "
          f"construction: gufo bench deterministic prompt stream "
          f"(driver-defined, not chat-templated) | "
          f"generation length: tg{args.gen} | state: warm "
          f"(per-process load + bench warmup excluded from tg timing) | "
          f"bench repetitions per run: {args.reps}")

    # Sacrificial warm-up run (kind W): absorbs the first-runs clock
    # ramp measured in null-run1 (F16-010 record S4), where the first
    # runs of every kind read high and all kinds settle together.
    # Logged and recorded, excluded from every group and verdict.
    wlog = out / "run00_W.log"
    print(f"[rig] run00_W (warm-up, discarded): bin={bin_a} model={model}")
    wrc, wwall, wparsed, _ = run_bench(
        bin_a, model, args.depth, args.prompt_len, args.gen,
        args.reps, wlog, args.extra_bench_arg)
    if wrc != 0 or wparsed is None:
        print(f"[rig] warm-up FAILED rc={wrc}; see {wlog}", file=sys.stderr)
        return 3
    warmup = {"tg_tps": wparsed[0], "wall_s": round(wwall, 2),
              "log": str(wlog)}
    print(f"[rig] run00_W: tg{args.gen} @ d{args.depth} = {wparsed[0]} t/s "
          f"(discarded)")

    rows = []
    for idx, kind in enumerate(SCHEDULE, start=1):
        run_id = f"run{idx:02d}_{kind}"
        log_path = out / f"{run_id}.log"
        print(f"[rig] {run_id}: bin={binaries[kind]} model={models[kind]}")
        rc, wall, parsed, cmd = run_bench(
            binaries[kind], models[kind], args.depth, args.prompt_len, args.gen,
            args.reps, log_path, args.extra_bench_arg)
        if rc != 0 or parsed is None:
            print(f"[rig] {run_id} FAILED rc={rc} parsed={parsed}; "
                  f"see {log_path}", file=sys.stderr)
            fail = {"rig": "F16-010 contention_rig", "verdict": "RUN_FAILED",
                    "failed_run": run_id, "rc": rc, "rows": rows}
            (out / "verdict.json").write_text(json.dumps(fail, indent=2))
            return 3
        tg, tg_inner = parsed
        rows.append({
            "run_id": run_id, "seq": idx, "kind": kind,
            "label": labels[kind], "binary": str(binaries[kind]),
            "model": str(models[kind]), "depth": args.depth,
            "construction": "gufo bench deterministic prompt stream (driver-defined)",
            "prompt_len": args.prompt_len,
            "gen": args.gen, "bench_reps": args.reps, "warm": True,
            "tg_tps": tg, "tg_inner_spread": tg_inner,
            "wall_s": round(wall, 2), "log": str(log_path),
        })
        print(f"[rig] {run_id}: tg{args.gen} @ d{args.depth} = {tg} t/s "
              f"(wall {wall:.1f}s)")

    a_vals = [r["tg_tps"] for r in rows if r["kind"] == "A"]
    b_vals = [r["tg_tps"] for r in rows if r["kind"] == "B"]
    c_vals = [r["tg_tps"] for r in rows if r["kind"] == "C"]

    # Block medians over the A/B sequence: 3 consecutive blocks of 3.
    ab_seq = [(r["kind"], r["tg_tps"]) for r in rows if r["kind"] in ("A", "B")]
    block_ratios = []
    for blk in range(3):
        part = ab_seq[blk * 3:(blk + 1) * 3]
        av = [v for k, v in part if k == "A"]
        bv = [v for k, v in part if k == "B"]
        if av and bv:
            block_ratios.append(median(bv) / median(av))
    ratio = median(b_vals) / median(a_vals)
    min_of_medians = min(block_ratios) if block_ratios else None
    drift = (c_vals[-1] / c_vals[0]) if len(c_vals) >= 2 else None
    contention = drift is not None and abs(drift - 1.0) > CONTROL_DRIFT_LIMIT
    in_null_band = NULL_BAND[0] <= ratio <= NULL_BAND[1]

    verdict = {
        "rig": "F16-010 contention_rig",
        "schedule": SCHEDULE,
        "depth": args.depth,
        "construction": "gufo bench deterministic prompt stream (driver-defined)",
        "prompt_len": args.prompt_len,
        "gen": args.gen, "bench_reps": args.reps, "warm": True,
        "binaries": {
            "A": {"path": str(bin_a), "label": args.label_a,
                  "sha256": sha256_of(bin_a)},
            "B": {"path": str(bin_b), "label": args.label_b,
                  "sha256": sha256_of(bin_b)},
            "C": {"path": str(ctl_bin), "sha256": sha256_of(ctl_bin)},
        },
        "models": {
            "AB": {"path": str(model), "sha256": sha256_of(model)},
            "C": {"path": str(ctl_model), "sha256": sha256_of(ctl_model)},
        },
        "warmup": warmup,
        "rows": rows,
        "groups": {
            "A": {"values": a_vals, "median": median(a_vals),
                  "spread": spread(a_vals)},
            "B": {"values": b_vals, "median": median(b_vals),
                  "spread": spread(b_vals)},
            "C": {"values": c_vals, "median": median(c_vals),
                  "spread": spread(c_vals)},
        },
        "ratio_median_B_over_A": ratio,
        "block_ratios": block_ratios,
        "min_of_medians_ratio": min_of_medians,
        "control_drift_last_over_first": drift,
        "control_drift_limit": CONTROL_DRIFT_LIMIT,
        "null_band": list(NULL_BAND),
        "ratio_in_null_band": in_null_band,
        "verdict": "CONTENTION_SUSPECT" if contention else "OK",
    }
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2))
    print(f"[rig] median A={median(a_vals)} B={median(b_vals)} "
          f"C={median(c_vals)} t/s")
    print(f"[rig] ratio B/A (medians) = {ratio:.4f} | block ratios = "
          f"{[round(x, 4) for x in block_ratios]} | min-of-medians = "
          f"{min_of_medians:.4f}")
    print(f"[rig] spreads: A={spread(a_vals):.4f} B={spread(b_vals):.4f} "
          f"C={spread(c_vals):.4f} | control drift = "
          f"{drift if drift is None else round(drift, 4)}")
    print(f"[rig] null band {NULL_BAND}: ratio in band = {in_null_band}")
    if contention:
        print("[rig] VERDICT: CONTENTION_SUSPECT -- control rows drifted "
              f"beyond +/-{CONTROL_DRIFT_LIMIT}; A/B verdict withheld.")
        return 2
    print("[rig] VERDICT: OK (machine-readable verdict in verdict.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
