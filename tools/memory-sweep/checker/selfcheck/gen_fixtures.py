"""Generate synthetic sampler-CSV fixtures for checker SELF-CHECK.
TOOL VALIDATION ONLY -- synthetic data, NOT ladder evidence, NOT an
engine run. Deterministic (no RNG). Run: python3 gen_fixtures.py"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = 1700000000.0
HEADER = ["ts", "mem_info_gtt_used", "kfd_svm_range_restore_work_per_s",
          "kfd_svm_restore_calls_per_s", "kfd_svm_range_restore_work",
          "restore_pages_per_s"]
# phases: rows BASE+0..BASE+360; load 60, steady 120..300, end 360
def jit(i, amp=0.4): return ((i * 7) % 5) * amp / 4.0
def write_run(case, label, tokens, fn, unavailable=False, waydown=False):
    d = os.path.join(HERE, case, label); os.makedirs(d, exist_ok=True)
    rows, cum = [], 0.0
    for i in range(0, 361):
        ts = BASE + i
        if unavailable:
            per, xc, cums = "unavailable", "unavailable", "unavailable"
        else:
            v = fn(i, ts); cum += v
            per = "%.3f" % v; xc = "%.3f" % (v * 1.1 + 0.5); cums = "%.1f" % cum
        rows.append(["%.1f" % ts, "1000000000", per, xc, cums, "%.2f" % (0 if unavailable else v * 20)])
    with open(os.path.join(d, "sampler.csv"), "w") as f:
        f.write("# evict-sampler start\n"); f.write(",".join(HEADER) + "\n")
        for r in rows: f.write(",".join(r) + "\n")
        f.write("# evict-sampler stop\n")
    with open(os.path.join(d, "engine.log"), "w") as f:
        f.write("# evict-sampler start\nengine synthetic log (selfcheck only)\n")
        if waydown:
            f.write("%.1f SYNTHETIC_TRIM synthetic trim event\n" % (BASE + 200))
        f.write("# evict-sampler stop\n")
    man = {"label": label, "context_tokens": tokens, "cap_C_bytes": 137438953472,
           "t_load_start": BASE + 60, "t_steady_start": BASE + 120,
           "t_steady_end": BASE + 300, "t_run_end": BASE + 360,
           "waydown_run": waydown, "trim_log_pattern": "SYNTHETIC_TRIM",
           "sampler_csv": "sampler.csv", "engine_log": "engine.log"}
    with open(os.path.join(d, "manifest.json"), "w") as f: json.dump(man, f, indent=2)
STEADY0 = 120  # index where STEADY starts
def flat(v): return lambda i, ts: v + jit(i)
def drift128(i, ts):
    if i < STEADY0: return 2.0 + jit(i)
    frac = (i - STEADY0) / 180.0
    return 2.0 + 10.0 * frac + jit(i)
# case 1: flat pair + rising 262k -> flat PASS, rise PASS
write_run("case_pass", "32k", 32768, flat(2.0))
write_run("case_pass", "128k", 131072, flat(2.2))
write_run("case_pass", "262k", 262144, flat(30.0))
write_run("case_pass", "500k", 500000, flat(34.0), waydown=True)
# case 2: drifting 128k -> flat FAIL, rise FAIL (dependence)
write_run("case_drift128", "32k", 32768, flat(2.0))
write_run("case_drift128", "128k", 131072, drift128)
write_run("case_drift128", "262k", 262144, flat(30.0))
write_run("case_drift128", "500k", 500000, flat(34.0), waydown=True)
# case 3: primary unavailable everywhere -> INCONCLUSIVE, never PASS
for lab, tok, wd in (("32k", 32768, False), ("128k", 131072, False), ("262k", 262144, False), ("500k", 500000, True)):
    write_run("case_unavailable", lab, tok, flat(0.0), unavailable=True, waydown=wd)
for case, exp in (("case_pass", {"flat_low_end": "PASS", "nonlinear_rise_262k": "PASS", "overall": "INCONCLUSIVE"}),
                  ("case_drift128", {"flat_low_end": "FAIL", "nonlinear_rise_262k": "FAIL", "overall": "FAIL"}),
                  ("case_unavailable", {"flat_low_end": "INCONCLUSIVE", "nonlinear_rise_262k": "INCONCLUSIVE", "overall": "INCONCLUSIVE"})):
    with open(os.path.join(HERE, case, "expected.json"), "w") as f: json.dump(exp, f, indent=2)
print("fixtures generated under", HERE)
