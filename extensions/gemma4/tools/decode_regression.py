#!/usr/bin/env python3
# F16-064: decode regression battery checker.
#
# Locks Phase 3's decode gains as battery citizens. Two check families,
# both fed by ONE pinned fixture definition (like compared with like):
#
#   fixture: gufo bench -m <E4B F16 GGUF> -p 128 -n 256 -d <depth> -r 1
#   (the standard bench fixture of F16-058 / F16-063; the tg256 row is
#   the decode rate; depths are the F16-004 protocol depths
#   0 / 512 / 2048 / 8192 / 24576, always depth-stated)
#
# (a) depth-curve check: tg256 t/s at every protocol depth must stay
#     within the tolerance band of the locked baseline
#     (tools/decode_regression_baseline.json).
# (b) roofline check: the F16-063 dashboard's blended attributed GB/s
#     and the named per-kernel floors (ffn_gate_up, ffn_down, lm_head)
#     at d0 and d2048 must stay within the same band of baseline.
#
# Tolerance-band derivation (F16-010 contention rig, banked null
# results -- NOT invented): the rig ran an unchanged binary against
# itself and read headline ratio 0.9957x, inside its 0.99-1.03 verdict
# band, with per-leg spreads <= 1.54%; the rig withholds verdicts as
# CONTENTION_SUSPECT when control drift exceeds +/-3%. The largest
# deviation the null experiment attributes to noise is therefore 3%,
# so the battery band is [0.97, 1.03] x baseline: a drop below 0.97x
# baseline is signal, not noise, and FAILS. Rises above 1.03x are
# reported as ABOVE_BAND (an improvement to re-baseline deliberately,
# never a failure). The contention guard mirrors the rig: the d0
# control leg runs twice (start and end of the runner); drift beyond
# +/-3% withholds the verdict as CONTENTION_SUSPECT (exit 2).
# F16-064 investigator addition (2026-12-03): the guard is also
# ABSOLUTE -- if the mean d0 control is itself below 0.97x the
# baseline d0, the run is uniformly contended (on this shared APU
# the resident Gufo serving a request swings bench d0 between
# ~21.6 and ~9.3 t/s with depth explaining none of it; interleaved
# ABBA evidence in F16-064_RECORD.md) and the verdict is withheld
# as CONTENTION_SUSPECT instead of convicting the engine.
#
# Exit codes: 0 = PASS, 1 = FAIL (regression), 2 = CONTENTION_SUSPECT,
# 77 = SKIP (inputs missing, ctest convention).
#
# Usage:
#   decode_regression.py check --baseline BASE.json \
#       --bench-log d0=LOG [d512=LOG ...] [--bench-log d0b=LOG] \
#       [--dashboard DASH.json]
#   decode_regression.py measure --bench-log d0=LOG ... \
#       [--dashboard DASH.json] --out MEASURED.json
#   decode_regression.py self-test
import json, re, sys

BAND_LO = 0.97   # F16-010: +/-3% is the noise ceiling (see header)
BAND_HI = 1.03
DEPTHS = [0, 512, 2048, 8192, 24576]
ROOFLINE_DEPTHS = [0, 2048]
KERNEL_FLOORS = ["ffn_gate_up", "ffn_down", "lm_head"]
TG_RE = re.compile(r"\|\s*tg256(?:\s*@\s*d\d+)?\s*\|\s*([0-9]+(?:\.[0-9]+)?)")

def parse_tg(path):
    with open(path) as f:
        m = TG_RE.findall(f.read())
    if not m:
        raise ValueError(f"no tg256 row in {path}")
    return float(m[-1])

def collect(bench_logs, dashboard_path):
    got = {"tg": {}, "roofline": {}}
    for label, path in bench_logs.items():
        got["tg"][label] = parse_tg(path)
    if dashboard_path:
        with open(dashboard_path) as f:
            dash = json.load(f)
        for d in ROOFLINE_DEPTHS:
            e = dash[f"d{d}"]
            row = {"blended_GBs": e["blended_GBs"]}
            for k in KERNEL_FLOORS:
                row[k] = e["consumers"][k]["GBs"]
            got["roofline"][f"d{d}"] = row
    return got

def check(baseline, got, control_a=None, control_b=None):
    lines, fails = [], 0
    if control_a is not None and control_b is not None:
        drift = abs(control_a - control_b) / ((control_a + control_b) / 2)
        lines.append(f"contention control d0: {control_a:.2f} vs "
                     f"{control_b:.2f} t/s, drift {drift*100:.2f}%")
        if drift > 0.03:
            lines.append("VERDICT CONTENTION_SUSPECT (control drift "
                         "> 3%, F16-010 rig rule) -- no verdict")
            return 2, lines
        # Absolute control gate (F16-064 investigator fix, 2026-12-03):
        # the drift guard alone cannot see a UNIFORMLY contended run --
        # the 2026-12-03 gpu_battery run read drift 0.91% with every leg
        # at ~0.76x baseline, because the resident Gufo was actively
        # serving on the shared APU for the whole run (interleaved-d0
        # ABBA evidence: d0 itself swings 21.68 -> 9.26 -> 21.61 t/s in
        # lockstep with resident CPU time; depth explains none of it).
        # If the mean d0 control itself is below the band, the machine
        # state, not the engine, is convicted: withhold the verdict.
        ctrl_mean = (control_a + control_b) / 2
        base0 = baseline["tg"]["d0"]
        if ctrl_mean < BAND_LO * base0:
            lines.append(f"contention control d0 mean {ctrl_mean:.2f} "
                         f"vs baseline {base0:.2f} "
                         f"ratio {ctrl_mean/base0:.4f} < {BAND_LO}")
            lines.append("VERDICT CONTENTION_SUSPECT (uniformly slow "
                         "machine state; d0 control below band, F16-064 "
                         "absolute control gate) -- no verdict")
            return 2, lines
    for d in DEPTHS:
        label, base = f"d{d}", baseline["tg"][f"d{d}"]
        if label not in got["tg"]:
            lines.append(f"tg {label}: MISSING INPUT"); fails += 1; continue
        v, r = got["tg"][label], got["tg"][label] / base
        st = "FAIL" if r < BAND_LO else ("ABOVE_BAND" if r > BAND_HI else "ok")
        if st == "FAIL": fails += 1
        lines.append(f"tg {label}: {v:.2f} t/s vs baseline {base:.2f} "
                     f"ratio {r:.4f} band [{BAND_LO}, {BAND_HI}] {st}")
    for d in ROOFLINE_DEPTHS:
        label = f"d{d}"
        if label not in got.get("roofline", {}):
            lines.append(f"roofline {label}: MISSING INPUT"); fails += 1; continue
        for k in ["blended_GBs"] + KERNEL_FLOORS:
            base = baseline["roofline"][label][k]
            v, r = got["roofline"][label][k], got["roofline"][label][k] / base
            st = "FAIL" if r < BAND_LO else ("ABOVE_BAND" if r > BAND_HI else "ok")
            if st == "FAIL": fails += 1
            lines.append(f"roofline {label} {k}: {v:.2f} GB/s vs "
                         f"baseline {base:.2f} ratio {r:.4f} {st}")
    lines.append("VERDICT " + ("FAIL" if fails else "PASS") +
                 f" ({fails} failing check(s))")
    return (1 if fails else 0), lines

def self_test():
    base = {"tg": {f"d{d}": 20.0 for d in DEPTHS},
            "roofline": {f"d{d}": {"blended_GBs": 175.0,
                         "ffn_gate_up": 200.0, "ffn_down": 199.0,
                         "lm_head": 186.0} for d in ROOFLINE_DEPTHS}}
    good = {"tg": {f"d{d}": 19.9 for d in DEPTHS},
            "roofline": {f"d{d}": dict(v) for d, v in
                         ((d, base["roofline"][f"d{d}"]) for d in ROOFLINE_DEPTHS)}}
    cases = []
    rc, _ = check(base, good, 19.9, 19.85); cases.append(("clean", rc == 0))
    bad = json.loads(json.dumps(good)); bad["tg"]["d8192"] = 17.0
    rc, _ = check(base, bad); cases.append(("tg-drop-15pct-fails", rc == 1))
    bad2 = json.loads(json.dumps(good))
    bad2["roofline"]["d0"]["ffn_gate_up"] = 170.0
    rc, _ = check(base, bad2); cases.append(("kernel-floor-drop-fails", rc == 1))
    rc, _ = check(base, good, 20.0, 18.0)
    cases.append(("contention-withholds", rc == 2))
    rc, _ = check(base, good, 15.0, 15.1)
    cases.append(("uniform-slow-withholds", rc == 2))
    edge = json.loads(json.dumps(good)); edge["tg"]["d0"] = 20.0 * 0.971
    rc, _ = check(base, edge); cases.append(("inside-band-passes", rc == 0))
    edge["tg"]["d0"] = 20.0 * 0.969
    rc, _ = check(base, edge); cases.append(("outside-band-fails", rc == 1))
    ok = all(v for _, v in cases)
    for name, v in cases:
        print(f"self-test {name}: {'ok' if v else 'BROKEN'}")
    print("SELF-TEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1

def main(argv):
    if len(argv) < 2:
        print(__doc__); return 77
    mode, args = argv[1], argv[2:]
    if mode == "self-test":
        return self_test()
    opts, logs = {}, {}
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("--baseline", "--dashboard", "--out"):
            opts[a[2:]] = args[i + 1]; i += 2
        elif a == "--bench-log":
            k, v = args[i + 1].split("=", 1); logs[k] = v; i += 2
        else:
            print(f"unknown arg {a}"); return 77
    try:
        got = collect(logs, opts.get("dashboard"))
    except (OSError, ValueError, KeyError) as e:
        print(f"SKIP: cannot collect inputs: {e}"); return 77
    if mode == "measure":
        with open(opts["out"], "w") as f:
            json.dump(got, f, indent=1, sort_keys=True)
        print(f"measured -> {opts['out']}"); return 0
    if mode == "check":
        try:
            with open(opts["baseline"]) as f:
                baseline = json.load(f)
        except (OSError, KeyError) as e:
            print(f"SKIP: no baseline: {e}"); return 77
        ca = got["tg"].get("d0"); cb = got["tg"].get("d0b")
        rc, lines = check(baseline, got, ca, cb)
        print("\n".join(lines))
        return rc
    print(f"unknown mode {mode}"); return 77

if __name__ == "__main__":
    sys.exit(main(sys.argv))
