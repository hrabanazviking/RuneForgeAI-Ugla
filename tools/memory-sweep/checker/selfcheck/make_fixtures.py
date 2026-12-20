#!/usr/bin/env python3
"""Synthetic fixtures for crit_shed_return self-check. TOOL VALIDATION
ONLY -- not ladder evidence. Deterministic; timestamps ISO-8601 -05:00."""
import json, os
from datetime import datetime, timedelta, timezone
HERE = os.path.dirname(os.path.abspath(__file__))
TZ = timezone(timedelta(hours=-5))
BASE = datetime(2026, 12, 19, 0, 0, 0, tzinfo=TZ).timestamp()
GIB = 2 ** 30
C = 100 * GIB; T = C - max(0.12 * C, 6 * GIB)
def iso(off): return datetime.fromtimestamp(BASE + off, TZ).isoformat()
def usage_case1(off):
    if off < 100: return 0.50
    if off < 110: return 0.87
    if off < 120: return 0.93
    if off < 147: return 0.96
    if off == 147: return 0.84
    if off == 148: return 0.83
    if off == 149: return 0.82
    if off < 167: return 0.84
    if off == 167: return 0.80
    if off == 168: return 0.79
    if off == 169: return 0.78
    return 0.70
def usage_case2(off):
    if off < 100: return 0.50
    if off < 110: return 0.87
    if off < 120: return 0.93
    if off < 152: return 0.96
    if off == 152: return 0.84
    if off == 153: return 0.83
    return 0.80
TRANS1 = [(100, "NORMAL", "WATCH"), (110, "WATCH", "SHED_1"), (120, "SHED_1", "SHED_2"),
          (150, "SHED_2", "SHED_1"), (170, "SHED_1", "WATCH")]
TRANS2 = [(100, "NORMAL", "WATCH"), (110, "WATCH", "SHED_1"), (120, "SHED_1", "SHED_2"),
          (155, "SHED_2", "WATCH")]
ENV = "JOIN_TOL_S=2\nEXIT_CONFIRM_SAMPLES=3\nMIN_DWELL_S=10\nPOST_EXIT_CONTINUATION_S=30\nTRIM_SETTLE_S=30\nPOST_TRIM_WINDOW_S=60\nBASE_TOL_MULT=1.5\nBASE_TOL_ABS=5.0\nRETURN_SUSTAIN_FRAC=0.95\nTHRASH_PER_S=50\n"
def build(name, dur, usage, trans, with_trim_pattern, with_trim_line, shutdown_off=None, expected=None):
    d = os.path.join(HERE, name); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "sampler.csv"), "w") as f:
        f.write("ts,mem_info_gtt_used,kfd_svm_range_restore_work_per_s,kfd_svm_restore_calls_per_s\n")
        for off in range(dur + 1):
            f.write(f"{BASE + off:.0f},{int(usage(off) * T)},2.0,2.0\n")
    lines = []
    for off in range(0, dur + 1, 10):
        lines.append((off, f"{iso(off)} [INFO] [serve] event=progress generated_tokens={1000 + off}"))
    for off, a, b in trans:
        lines.append((off, f"{iso(off)} [INFO] [memory] event=pressure_rung from={a} to={b} used_frac={usage(off):.2f} psi_some=0.0"))
    if with_trim_line:
        lines.append((200, f"{iso(200)} [INFO] [memory] event=context_trim session=s1 tokens_before=500000 tokens_after=262000 checkpoint=none rung=WATCH"))
    if shutdown_off is not None:
        lines.append((shutdown_off, f"{iso(shutdown_off)} [INFO] [server] event=shutdown_requested signal=TERM"))
    lines.sort()
    with open(os.path.join(d, "engine.log"), "w") as f:
        for _, l in lines: f.write(l + "\n")
    with open(os.path.join(d, "sampler.stdout.log"), "w") as f:
        f.write(f"{iso(0)} # evict-sampler start\n")
        f.write(f"{iso(dur)} # evict-sampler stop\n")
    man = {"context_tokens": 500000, "cap_C_bytes": C, "t_load_start": BASE,
           "t_steady_start": BASE, "t_steady_end": BASE + 90, "t_run_end": BASE + dur,
           "waydown_run": True, "sampler_csv": "sampler.csv", "engine_log": "engine.log"}
    if with_trim_pattern: man["trim_log_pattern"] = "event=context_trim"
    with open(os.path.join(d, "manifest.json"), "w") as f: json.dump(man, f, indent=2)
    with open(os.path.join(d, "sweep.env"), "w") as f: f.write(ENV)
    with open(os.path.join(d, "expected.json"), "w") as f: json.dump(expected, f, indent=2)
build("case1_genuine_exit", 400, usage_case1, TRANS1, True, True,
      expected={"e": ["PASS", "OK"], "f": ["PASS", "OK"], "baseline_B": 2.0})
build("case2_exit_by_termination", 170, usage_case2, TRANS2, True, False, shutdown_off=160,
      expected={"e": ["FAIL", "EXIT_BY_TERMINATION"], "baseline_B": 2.0})
build("case3_no_trim_lines", 400, usage_case1, TRANS1, False, False,
      expected={"e": ["PASS", "OK"], "f": ["INCONCLUSIVE", "NO_LOG_SOURCE"], "baseline_B": 2.0})
print("fixtures built")
