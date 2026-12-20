#!/usr/bin/env python3
"""check_config.py -- MC9 sweep.env checker (stdlib only, W16 staging).

Parses sweep.env (KEY=VALUE), fails on missing or duplicate keys, derives
the budget quantities T and S from CAP_GIB using Vince S2.1 formulas
  R = max(0.12*C, 6 GiB);  T = C - R;  S = C - 0.04*C   (1 GiB = 2^30 bytes)
and prints the full threshold table in bytes and fractions of T.
No thresholds or addresses are hard-coded here beyond the required-key
names: every value comes from sweep.env (Household Law 7).
Usage: python3 check_config.py [path-to-sweep.env]
Exit: 0 = config complete and consistent; 1 = missing/duplicate/bad keys.
"""
import sys
from fractions import Fraction
from pathlib import Path

GIB = 2 ** 30

REQUIRED = [
    # machine / budget
    "CAP_GIB", "CAP_RECHECK_REQUIRED", "CAP_LIVE_LIMIT_PATH",
    "RESERVE_FRAC", "RESERVE_MIN_GIB", "HARDSTOP_FRAC",
    # ladder
    "WATCH_ENTER_FRAC", "WATCH_EXIT_FRAC", "WATCH_SAMPLE_INTERVAL_MS",
    "SHED_1_ENTER_FRAC", "SHED_1_EXIT_FRAC",
    "SHED_2_ENTER_FRAC", "SHED_2_EXIT_FRAC",
    "THRASH_PER_S", "THRASH_SUSTAIN_S",
    "EVICT_FAULT_COUNT", "EVICT_FAULT_WINDOW_S",
    "SHED_1_PASS_WIDTH_DIV", "SHED_1_PASS_WIDTH_MIN",
    "SHED_2_MICROBATCH_DIV", "SHED_2_MICROBATCH_MIN",
    # KV dtype / shed / trim
    "KV_DTYPE_Q8_FRAC", "KV_DTYPE_Q4_FRAC", "KV_DTYPE_AT_SHED_2",
    "KV_SHED_STEP_GIB", "KV_SHED_WAIT_S", "CONTEXT_TRIM_OVERAGE_FRAC",
    # depths / fixtures
    "DEPTHS", "FIXTURE_LABELS", "NATIVE_CONTEXT",
    "CONTEXT_32768", "YARN_32768", "CONTEXT_131072", "YARN_131072",
    "CONTEXT_262144", "YARN_262144", "CONTEXT_524288", "YARN_524288",
    # serve
    "HOST", "PORT", "GGUF_PATH", "LOG_LEVEL",
    # gates / preflight
    "MIN_UPTIME_S", "MIN_MEMAVAILABLE_GIB", "FLOCK_PATH",
    "ABORT_MEM_FLOOR_GIB",
    # sampler
    "EVICT_SAMPLER_REL", "EVICT_SAMPLER_BANKED_PATH", "EVICT_SAMPLER",
    "SAMPLER_PREFLIGHT_MUST_EXIST", "SAMPLER_INTERVAL_S",
    # W5 criteria parameters (S8; THRASH_* above are W5 parameters too)
    "SMOOTH_W_S", "SMOOTH_MIN_VALID", "COVERAGE_MIN", "GAP_MAX_S",
    "BASELINE_WARMUP_S", "MIN_STEADY_S",
    "FLAT_LEVEL_MULT", "FLAT_LEVEL_ABS", "FLAT_SLOPE_PER_S",
    "FLAT_DRIFT_FRAC", "RISE_FACTOR", "RISE_FLOOR_ABS", "RISE_ABS",
    "RISE_SUSTAIN_S", "XCHECK_FLOOR", "XCHECK_FACTOR", "JOIN_TOL_S",
    "EXIT_CONFIRM_SAMPLES", "MIN_DWELL_S", "POST_EXIT_CONTINUATION_S",
    "TRIM_SETTLE_S", "POST_TRIM_WINDOW_S", "BASE_TOL_MULT",
    "BASE_TOL_ABS", "RETURN_SUSTAIN_FRAC",
]
# Keys allowed to be empty at staging (run-time-resolved placeholders).
ALLOW_EMPTY = {"CAP_LIVE_LIMIT_PATH", "EVICT_SAMPLER"}


def parse(path):
    cfg, dups = {}, []
    for lineno, raw in enumerate(Path(path).read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"line {lineno}: not KEY=VALUE: {raw!r}")
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if key in cfg:
            dups.append(key)
        cfg[key] = value
    return cfg, dups


def frac(text):
    return Fraction(text)  # exact decimal -> fraction, no float error


def show(label, gib):
    b = gib * GIB
    btxt = str(b.numerator // b.denominator) if b.denominator == 1 else f"{float(b):.1f}"
    print(f"  {label:<38} {float(gib):>10.4f} GiB   {btxt:>16} bytes")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("sweep.env"))
    try:
        cfg, dups = parse(path)
    except (OSError, ValueError) as exc:
        print(f"FAIL: cannot parse {path}: {exc}")
        return 1
    errors = []
    if dups:
        errors.append(f"duplicate keys: {sorted(set(dups))}")
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        errors.append(f"missing keys: {missing}")
    empty = [k for k in REQUIRED if k in cfg and cfg[k] == "" and k not in ALLOW_EMPTY]
    if empty:
        errors.append(f"empty values not allowed: {empty}")
    if errors:
        for e in errors:
            print(f"FAIL: {e}")
        return 1
    unset = [k for k in sorted(ALLOW_EMPTY) if cfg.get(k, "") == ""]
    # Derive budget (formulas from sweep.env values, Vince S2.1).
    # MC9-R8: the judged budget C is BUDGET_GIB when the sweep env sets it
    # (scaled-budget sweep, ruling 2026-12-19 11:14 EST); else CAP_GIB.
    C = frac(cfg.get("BUDGET_GIB", cfg["CAP_GIB"]))
    R = max(frac(cfg["RESERVE_FRAC"]) * C, frac(cfg["RESERVE_MIN_GIB"]))
    T = C - R
    S = C - frac(cfg["HARDSTOP_FRAC"]) * C
    print(f"sweep.env OK: {len(cfg)} keys, {len(REQUIRED)} required, no duplicates")
    for k in unset:
        print(f"  NOTE: {k} is UNSET (run-time-resolved placeholder; preflight must resolve it)")
    print(f"\nBudget at CAP_GIB={cfg['CAP_GIB']} GiB (R = max({cfg['RESERVE_FRAC']}*C, {cfg['RESERVE_MIN_GIB']} GiB); T = C - R; S = C - {cfg['HARDSTOP_FRAC']}*C):")
    show("C (configured cap)", C)
    show("R (driver reserve)", R)
    show("T (target; thresholds are fractions of T)", T)
    show("S (hard stop; never allocate past)", S)
    print("\nLadder thresholds (fractions of T):")
    rows = [
        ("WATCH enter  (> WATCH_ENTER_FRAC*T)", "WATCH_ENTER_FRAC"),
        ("WATCH exit   (< WATCH_EXIT_FRAC*T)", "WATCH_EXIT_FRAC"),
        ("SHED_1 enter (>= SHED_1_ENTER_FRAC*T)", "SHED_1_ENTER_FRAC"),
        ("SHED_1 exit  (< SHED_1_EXIT_FRAC*T)", "SHED_1_EXIT_FRAC"),
        ("SHED_2 enter (>= SHED_2_ENTER_FRAC*T)", "SHED_2_ENTER_FRAC"),
        ("SHED_2 exit  (< SHED_2_EXIT_FRAC*T)", "SHED_2_EXIT_FRAC"),
        ("KV fp16->q8_0 (KV_DTYPE_Q8_FRAC*T)", "KV_DTYPE_Q8_FRAC"),
        ("KV q8_0->q4_0 (KV_DTYPE_Q4_FRAC*T)", "KV_DTYPE_Q4_FRAC"),
    ]
    for label, key in rows:
        f = frac(cfg[key])
        gib = f * T
        b = gib * GIB
        btxt = str(b.numerator // b.denominator) if b.denominator == 1 else f"{float(b):.1f}"
        print(f"  {label:<38} frac={float(f):.2f}  {float(gib):>10.4f} GiB   {btxt:>16} bytes")
    print(f"\nTriggers: THRASH >= {cfg['THRASH_PER_S']}/s for {cfg['THRASH_SUSTAIN_S']} s => at least SHED_1; "
          f"EVICT_FAULT >= {cfg['EVICT_FAULT_COUNT']} in {cfg['EVICT_FAULT_WINDOW_S']} s => SHED_2; "
          f"admission dtype at SHED_2 = {cfg['KV_DTYPE_AT_SHED_2']}")
    print(f"Depths: {cfg['DEPTHS']} (labels {cfg['FIXTURE_LABELS']}); native context {cfg['NATIVE_CONTEXT']}; "
          f"yarn flags: 32768={cfg['YARN_32768']} 131072={cfg['YARN_131072']} 262144={cfg['YARN_262144']} 524288={cfg['YARN_524288']}")
    print(f"Gates: MIN_UPTIME_S={cfg['MIN_UPTIME_S']} MIN_MEMAVAILABLE_GIB={cfg['MIN_MEMAVAILABLE_GIB']} "
          f"ABORT_MEM_FLOOR_GIB={cfg['ABORT_MEM_FLOOR_GIB']} FLOCK_PATH={cfg['FLOCK_PATH']}")
    print("W5 parameters: PROPOSED -- pending MC8 ratification (verdicts from them must be labelled UNRATIFIED_PARAMETERS)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
