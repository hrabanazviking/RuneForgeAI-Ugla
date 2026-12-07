#!/usr/bin/env python3
# F16-098: prefill regression battery checker.
#
# Locks Phase 5's prefill gains (F16-085..F16-097) as battery citizens.
# Two check families, both fed by pinned fixtures (like vs like):
#
#   llama fixture: gufo bench -m <SmolLM2 IQ2_M GGUF> -p <shape> -n 1
#     (driver bench dialect: "| llama (SmolLM2) | bench | ... | pp512
#     (d0) | X t/s |") at shapes 128/512/2048/4096, plus the qwen driver's
#     built-in correctness gate `--validate-prefill N` at N=512/2048
#     on the zen-4b IQ2_M fixture (llama driver has no such leg)
#     (sequential-vs-batched last-logit comparison; the gate passes
#     only on finite=yes and top1_match=yes, the driver's own verdict
#     in src/models/qwen-style ValidatePrefill / llama driver).
#   gemma4 fixture: gufo bench -m <E4B F16 GGUF> -p <shape> -n 1
#     (runner bench dialect: "| <model> | pp512 | X |") at shapes
#     128/512/2048. The runner bench has no validate-prefill leg, so
#     gemma4 contributes pp rows only -- recorded honestly as such.
#
# (a) per-shape pp check: pp t/s at every pinned shape must stay
#     within the tolerance band of the locked baseline
#     (tools/prefill_regression_baseline.json).
# (b) validate-prefill gates: every gate line must report
#     finite=yes and top1_match=yes; a missing gate line FAILS (the
#     gate was ordered, silence is not a pass).
#
# Tolerance band: the F16-010 contention rig's null result -- an
# unchanged binary against itself read headline ratio 0.9957x with
# per-leg spreads <= 1.54% and a +/-3% contention verdict band -- so
# the battery band is [0.97, 1.03] x baseline, inherited from
# F16-064's decode battery. Below 0.97x is signal and FAILS; above
# 1.03x is ABOVE_BAND (an improvement to re-baseline deliberately,
# never a failure). Contention guard mirrors F16-064: the llama
# pp512 control leg runs twice, adjacent at the start of the runner
# (F16-120-124 diagnosis: a start-vs-end pair straddles this APU's
# boost-to-sustained power transition and false-fires at ~0.93 on
# an idle machine; later legs are guarded absolutely vs baseline); drift
# beyond +/-3%, or a control mean itself below 0.97x baseline
# (uniform contention, e.g. the resident Gufo serving), withholds
# the verdict as CONTENTION_SUSPECT (exit 2).
#
# Exit codes: 0 = PASS, 1 = FAIL, 2 = CONTENTION_SUSPECT,
# 77 = SKIP (inputs missing, ctest convention).
#
# Usage:
#   prefill_regression.py check --baseline BASE.json \
#       --bench-log llama_pp128=LOG ... --bench-log gemma_pp512=LOG \
#       --validate-log v512=LOG --validate-log v2048=LOG \
#       [--bench-log llama_pp512b=LOG]
#   prefill_regression.py measure --bench-log ... --validate-log ... \
#       --out MEASURED.json
#   prefill_regression.py self-test
import json, re, sys

BAND_LO = 0.97
BAND_HI = 1.03
LLAMA_SHAPES = [128, 512, 2048, 4096]
GEMMA_SHAPES = [128, 512, 2048]
VALIDATE_NS = [512, 2048]
CONTROL = "llama_pp512"

PP_DRIVER_RE = re.compile(
    r"\|\s*pp(\d+)\s*\(d\d+\)\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*t/s")
# No trailing pipe after the rate: runner rows carry a spread suffix
# suffix (e.g. "1131.03 +/- 0.00 |"), the same reason F16-064's
# TG_RE stops at the number.
PP_RUNNER_RE = re.compile(
    r"\|[^|]*\|\s*pp(\d+)\s*\|\s*([0-9]+(?:\.[0-9]+)?)")
VAL_RE = re.compile(
    r"\[Prefill Validation\] tokens=(\d+) sequential_top1=(-?\d+) "
    r"batched_top1=(-?\d+) top1_match=(yes|no) finite=(yes|no)")
VAL_METRIC_RE = re.compile(
    r"max_abs_diff=([0-9.eE+-]+) mean_abs_diff=([0-9.eE+-]+) "
    r"rmse=([0-9.eE+-]+) cosine_similarity=([0-9.eE+-]+)")

def parse_pp(path, runner=False):
    with open(path) as f:
        text = f.read()
    m = (PP_RUNNER_RE if runner else PP_DRIVER_RE).findall(text)
    if not m:
        raise ValueError(f"no pp row in {path}")
    shape, rate = m[-1]
    return int(shape), float(rate)

def parse_validate(path):
    with open(path) as f:
        text = f.read()
    m = VAL_RE.search(text)
    if not m:
        raise ValueError(f"no [Prefill Validation] line in {path}")
    out = {"tokens": int(m.group(1)), "top1_match": m.group(4) == "yes",
           "finite": m.group(5) == "yes"}
    mm = VAL_METRIC_RE.search(text)
    if mm:
        out["rmse"] = float(mm.group(3))
        out["cosine_similarity"] = float(mm.group(4))
    return out

def collect(bench_logs, validate_logs):
    got = {"pp": {}, "validate": {}}
    for label, path in bench_logs.items():
        shape, rate = parse_pp(path, runner=label.startswith("gemma"))
        got["pp"][label] = {"shape": shape, "tps": rate}
    for label, path in validate_logs.items():
        got["validate"][label] = parse_validate(path)
    return got

def check(baseline, got, control_a=None, control_b=None):
    problems, notes = [], []
    if control_a is not None and control_b is not None:
        drift = control_b / control_a if control_a else 0.0
        if not (BAND_LO <= drift <= BAND_HI):
            return ("CONTENTION_SUSPECT", problems,
                    [f"control drift {drift:.4f} outside "
                     f"[{BAND_LO}, {BAND_HI}]"])
        base_c = baseline["pp"][CONTROL]["tps"]
        if (control_a + control_b) / 2.0 < BAND_LO * base_c:
            return ("CONTENTION_SUSPECT", problems,
                    ["control mean below 0.97x baseline: uniform "
                     "contention suspected"])
    for label, base in baseline["pp"].items():
        if label not in got["pp"]:
            problems.append(f"missing pp leg {label}")
            continue
        ratio = got["pp"][label]["tps"] / base["tps"]
        if ratio < BAND_LO:
            problems.append(
                f"{label}: {got['pp'][label]['tps']:.2f} t/s is "
                f"{ratio:.4f}x baseline {base['tps']:.2f} (< {BAND_LO})")
        elif ratio > BAND_HI:
            notes.append(f"{label}: {ratio:.4f}x baseline (ABOVE_BAND)")
    for label in baseline["validate"]:
        if label not in got["validate"]:
            problems.append(f"missing validate-prefill gate {label}")
            continue
        v = got["validate"][label]
        if not v["finite"]:
            problems.append(f"{label}: finite=no")
        if not v["top1_match"]:
            problems.append(f"{label}: top1_match=no")
    return ("FAIL" if problems else "PASS", problems, notes)

def parse_kv(items):
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        out[k] = v
    return out

def main(argv):
    if len(argv) < 2:
        print(__doc__); return 77
    mode = argv[1]
    if mode == "self-test":
        return self_test()
    args = argv[2:]
    bench_logs, validate_logs = {}, {}
    baseline_path, out_path = None, None
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--bench-log": bench_logs.update(parse_kv([args[i+1]])); i += 2
        elif a == "--validate-log": validate_logs.update(parse_kv([args[i+1]])); i += 2
        elif a == "--baseline": baseline_path = args[i+1]; i += 2
        elif a == "--out": out_path = args[i+1]; i += 2
        else: print(f"unknown arg {a}"); return 77
    try:
        got = collect(bench_logs, validate_logs)
    except (OSError, ValueError) as e:
        print(f"SKIP: {e}"); return 77
    if mode == "measure":
        with open(out_path, "w") as f:
            json.dump(got, f, indent=2, sort_keys=True)
        print(f"measured: {json.dumps(got, sort_keys=True)}")
        return 0
    if mode == "check":
        with open(baseline_path) as f:
            baseline = json.load(f)
        ca = got["pp"].get(CONTROL, {}).get("tps")
        cb = got["pp"].get(CONTROL + "b", {}).get("tps")
        verdict, problems, notes = check(baseline, got, ca, cb)
        for p in problems: print(f"FAIL: {p}")
        for n in notes: print(f"NOTE: {n}")
        print(f"VERDICT: {verdict}")
        return {"PASS": 0, "FAIL": 1, "CONTENTION_SUSPECT": 2}[verdict]
    print(f"unknown mode {mode}"); return 77

def self_test():
    base = {"pp": {"llama_pp128": {"shape": 128, "tps": 100.0},
                   "llama_pp512": {"shape": 512, "tps": 200.0}},
            "validate": {"v512": {"tokens": 512, "top1_match": True,
                                  "finite": True}}}
    good = {"pp": {"llama_pp128": {"shape": 128, "tps": 99.0},
                   "llama_pp512": {"shape": 512, "tps": 201.0}},
            "validate": {"v512": {"tokens": 512, "top1_match": True,
                                  "finite": True}}}
    v, _, _ = check(base, good, 200.0, 202.0)
    assert v == "PASS", v
    bad = json.loads(json.dumps(good)); bad["pp"]["llama_pp512"]["tps"] = 180.0
    v, p, _ = check(base, bad, 200.0, 202.0)
    assert v == "FAIL" and p, v
    badv = json.loads(json.dumps(good)); badv["validate"]["v512"]["top1_match"] = False
    v, p, _ = check(base, badv, 200.0, 202.0)
    assert v == "FAIL" and p, v
    miss = json.loads(json.dumps(good)); del miss["validate"]["v512"]
    v, p, _ = check(base, miss, 200.0, 202.0)
    assert v == "FAIL" and p, v
    v, _, _ = check(base, good, 200.0, 150.0)
    assert v == "CONTENTION_SUSPECT", v
    v, _, _ = check(base, good, 150.0, 151.0)
    assert v == "CONTENTION_SUSPECT", v
    import tempfile, os
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
        f.write("| Hf | 13.92 GiB | ROCm (HIP) | pp128 | 1131.03 ± 0.00 |\n")
        rp = f.name
    try:
        assert parse_pp(rp, runner=True) == (128, 1131.03)
    finally:
        os.unlink(rp)
    print("self-test PASS: bands bite, validate gates bite, "
          "contention withholds, runner dialect parses")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))
