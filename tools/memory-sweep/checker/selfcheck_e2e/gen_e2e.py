#!/usr/bin/env python3
"""W13 E2E synthetic fixture generator -- TOOL VALIDATION ONLY.
Synthetic data validates the assembled checker pipeline (rung_tracker ->
checker __main__ -> report.py) only. It is NOT ladder evidence and NOT
an engine run. Deterministic, no RNG.
Cases:
  case_pass                          -> overall PASS (all 4 criteria PASS)
  case_mutant_exit_by_termination    -> shed_entry_exit FAIL/EXIT_BY_TERMINATION, overall FAIL
  case_mutant_primary_unavailable    -> overall INCONCLUSIVE, never PASS
Sampler CSVs carry the FULL Vince-spec header (W2 contract sect.3,
verbatim order, all 33 columns) so header-name loading is exercised on
the real shape. Log lines use leading-epoch timestamps (accepted by
both W9 rung_tracker and W11 crit_shed_return parsers) with
NORMAL/WATCH/SHED_1/SHED_2 spellings.
"""
import json, os, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
MC9 = os.path.dirname(os.path.dirname(HERE))
BASE = 1700000000.0
C = 137438953472  # 128 GiB
T = C - max(0.12 * C, 6 * 2**30)
HEADER = ["ts","mem_info_gtt_used","mem_info_vis_used","mem_info_gtt_total","mem_info_vis_total","evict_count_per_s","restore_count_per_s","restore_pages_per_s","evict_pages_per_s","minor_faults_per_s","major_faults_per_s","gpu_busy_pct","vram_used","vram_total","pss_kb","gtt_used_per_s","vis_used_per_s","rss_kb","anon_kb","anon_hugepages_kb","restore_calls_per_s","evict_calls_per_s","thp_anon_kb","thp_shmem_kb","kfd_svm_range_count","kfd_svm_restore_calls_per_s","kfd_svm_evict_calls_per_s","gpu_busy_percent","kfd_svm_range_restore_work","amdgpu_gem_userptr_count","amdgpu_gem_userptr_bytes","kfd_svm_range_restore_work_per_s"]
# phases (offsets): load 0..120, steady 120..300 (steady' 150..300), waydown 300..t_end
PH = {"t_load_start": 0, "t_steady_start": 120, "t_steady_end": 300}
def jit(i): return ((i * 7) % 5) * 0.1
def usage_500k(i):
    if i < 400: return 0.50
    if i < 410: return 0.87
    if i < 420: return 0.93
    if i < 450: return 0.96
    if i < 453: return [0.84, 0.83, 0.82][i - 450]
    if i < 470: return 0.84
    if i < 473: return [0.80, 0.79, 0.78][i - 470]
    return 0.70
def usage_500k_term(i):
    if i < 450: return usage_500k(i)
    if i < 453: return [0.84, 0.83, 0.82][i - 450]
    return 0.80
def prim_500k(i): return (34.0 + jit(i)) if i < 480 else (2.0 + jit(i) * 0.5)
TRANS_PASS = [(400,"NORMAL","WATCH"),(410,"WATCH","SHED_1"),(420,"SHED_1","SHED_2"),(452,"SHED_2","SHED_1"),(472,"SHED_1","WATCH")]
TRANS_TERM = [(400,"NORMAL","WATCH"),(410,"WATCH","SHED_1"),(420,"SHED_1","SHED_2"),(452,"SHED_2","WATCH")]
def write_run(case, label, tokens, dur, prim_fn, usage_fn, trans, trim_off, shutdown_off, unavailable):
    d = os.path.join(HERE, case, label); os.makedirs(d, exist_ok=True)
    cum = 0.0
    with open(os.path.join(d, "sampler.csv"), "w") as f:
        f.write("# evict-sampler start\n"); f.write(",".join(HEADER) + "\n")
        for i in range(dur + 1):
            ts = BASE + i; u = usage_fn(i); v = prim_fn(i); cum += v
            per = "unavailable" if unavailable else "%.3f" % v
            cum_s = "unavailable" if unavailable else "%.1f" % cum
            xc = "unavailable" if unavailable else "%.3f" % (v * 1.1 + 0.5)
            row = {"ts": "%.1f" % ts, "mem_info_gtt_used": str(int(u * T)), "mem_info_vis_used": "1000000000", "mem_info_gtt_total": str(C), "mem_info_vis_total": "17179869184", "evict_count_per_s": "0", "restore_count_per_s": "%.2f" % v, "restore_pages_per_s": "%.2f" % (v * 20), "evict_pages_per_s": "0", "minor_faults_per_s": "10", "major_faults_per_s": "0", "gpu_busy_pct": "85", "vram_used": "1000000000", "vram_total": "17179869184", "pss_kb": "1000000", "gtt_used_per_s": "0", "vis_used_per_s": "0", "rss_kb": "2000000", "anon_kb": "1500000", "anon_hugepages_kb": "0", "restore_calls_per_s": "%.2f" % v, "evict_calls_per_s": "0", "thp_anon_kb": "0", "thp_shmem_kb": "0", "kfd_svm_range_count": "128", "kfd_svm_restore_calls_per_s": xc, "kfd_svm_evict_calls_per_s": "0", "gpu_busy_percent": "85", "kfd_svm_range_restore_work": cum_s, "amdgpu_gem_userptr_count": "4", "amdgpu_gem_userptr_bytes": "1000000", "kfd_svm_range_restore_work_per_s": per}
            f.write(",".join(row[h] for h in HEADER) + "\n")
        f.write("# evict-sampler stop\n")
    lines = []
    for off in range(0, dur + 1, 10):
        lines.append((off, "%.1f [INFO] [serve] event=progress generated_tokens=%d" % (BASE + off, 1000 + off)))
    for off, a, b in trans:
        lines.append((off, "%.1f [INFO] [memory] event=pressure_rung from=%s to=%s used_frac=%.2f psi_some=0.0" % (BASE + off, a, b, usage_fn(off))))
    if trim_off is not None:
        lines.append((trim_off, "%.1f [INFO] [memory] event=context_trim session=s1 tokens_before=500000 tokens_after=262000 checkpoint=none rung=WATCH" % (BASE + trim_off)))
    if shutdown_off is not None:
        lines.append((shutdown_off, "%.1f [INFO] [server] event=shutdown_requested signal=TERM" % (BASE + shutdown_off)))
    lines.sort()
    with open(os.path.join(d, "engine.log"), "w") as f:
        for _, l in lines: f.write(l + "\n")
    with open(os.path.join(d, "sampler.stdout.log"), "w") as f:
        f.write("%.1f # evict-sampler start\n" % BASE); f.write("%.1f # evict-sampler stop\n" % (BASE + dur))
    man = {"label": label, "context_tokens": tokens, "cap_C_bytes": C, "t_load_start": BASE + PH["t_load_start"], "t_steady_start": BASE + PH["t_steady_start"], "t_steady_end": BASE + PH["t_steady_end"], "t_run_end": BASE + dur, "waydown_run": label == "500k", "trim_log_pattern": "event=context_trim", "sampler_csv": "sampler.csv", "engine_log": "engine.log"}
    with open(os.path.join(d, "manifest.json"), "w") as f: json.dump(man, f, indent=2)
def build_case(case, variant):
    root = os.path.join(HERE, case)
    if os.path.isdir(root): shutil.rmtree(root)
    unav = variant == "unavailable"
    flat = lambda v: (lambda i: v + jit(i))
    low_usage = lambda i: 0.50
    write_run(case, "32k", 32768, 700, flat(2.0), low_usage, [], None, None, unav)
    write_run(case, "128k", 131072, 700, flat(2.2), low_usage, [], None, None, unav)
    write_run(case, "262k", 262144, 700, flat(30.0), low_usage, [], None, None, unav)
    if variant == "pass" or unav:
        write_run(case, "500k", 500000, 700, prim_500k, usage_500k, TRANS_PASS, 500, None, unav)
    elif variant == "termination":
        write_run(case, "500k", 500000, 465, prim_500k, usage_500k_term, TRANS_TERM, None, 460, False)
    src = os.path.join(MC9, "sweep.env")
    if os.path.isfile(src): shutil.copyfile(src, os.path.join(root, "sweep.env"))
build_case("case_pass", "pass")
build_case("case_mutant_exit_by_termination", "termination")
build_case("case_mutant_primary_unavailable", "unavailable")
print("e2e fixtures generated under", HERE)
