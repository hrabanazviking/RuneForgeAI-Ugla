#!/usr/bin/env python3
# F16-012 baseline runner: untouched tree 1266de51 (verify bin) +
# F16-004 depth-curve bin (gufo-f16-p0 @ d575e02, bench plumbing only).
import subprocess, re, json, os, hashlib, time, sys
HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "src/gufo-f16-bench/baseline")
LOGS = os.path.join(OUT, "logs"); GREEDY = os.path.join(OUT, "greedy")
VERIFY = os.path.join(HOME, "src/gufo-f16-verify/build/gpu-test/gufo")
P0 = os.path.join(HOME, "src/gufo-f16-p0/build/gpu-test/gufo")
FIX = os.path.join(HOME, "src/gufo-fixtures-models")
ZEN = os.path.join(FIX, "zen")
LADDER = "/mnt/vault/finetune-master/gguf-ladder"
res_path = os.path.join(OUT, "results.json")
res = json.load(open(res_path)) if os.path.exists(res_path) else {}
def save():
    json.dump(res, open(res_path, "w"), indent=1)
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""): h.update(chunk)
    return h.hexdigest()
def run(tag, argv, timeout):
    lp = os.path.join(LOGS, tag + ".log")
    t0 = time.time()
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        out, rc = p.stdout + "\n[stderr]\n" + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")) + "\nTIMEOUT", -99
    with open(lp, "w") as f: f.write(out)
    print(f"[{time.strftime('%H:%M:%S')}] {tag} rc={rc} wall={time.time()-t0:.1f}s", flush=True)
    return out, rc, lp
QWEN = {"zen_iq2_s": f"{ZEN}/zen-4b.i1-IQ2_S.gguf", "zen_iq2_xs": f"{ZEN}/zen-4b.i1-IQ2_XS.gguf",
        "zen_iq2_m": f"{ZEN}/zen-4b.i1-IQ2_M.gguf", "zen_iq3_xxs": f"{ZEN}/zen-4b.i1-IQ3_XXS.gguf",
        "zen_f32": f"{HOME}/src/t3-fixtures/refs/zen.F32ref.gguf"}
LLAMA = {"smol_iq2_m": f"{FIX}/SmolLM2-1.7B-Instruct-heretic.i1-IQ2_M.gguf",
         "smol_iq1_s": f"{FIX}/SmolLM2-1.7B-Instruct-heretic.i1-IQ1_S.gguf",
         "ministral_q4km": f"{FIX}/ministral3/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"}
ALL = dict(QWEN); ALL.update(LLAMA); ALL["zen_iq1_s"] = f"{ZEN}/zen-4b.i1-IQ1_S.gguf"
BLOCKED = {"stories260k_f16": f"{FIX}/stories260K.F16.gguf", "synth512_f32": f"{FIX}/synth512.F32.gguf",
           "ple_f16": f"{LADDER}/gemma4-e4b-heretic-housetuned.F16.gguf",
           "ple_q8_0": f"{LADDER}/gemma4-e4b-heretic-housetuned.Q8_0.gguf",
           "ple_q4_k_m": f"{LADDER}/gemma4-e4b-heretic-housetuned.Q4_K_M.gguf"}
# ---- step 1: qwen depth curves (p0 bin, F16-004 mode) ----
def depth_curves():
    res.setdefault("decode_depth_curve", {})
    for name, model in QWEN.items():
        if name in res["decode_depth_curve"]: continue
        reps = "1" if name == "zen_f32" else "3"
        out, rc, lp = run(f"curve_{name}", [P0, "bench", "--model", model, "--depth-curve", "-r", reps], 3000)
        rows = {int(d): float(v) for d, v in re.findall(r"tg128 @ d(\d+)\s*\|\s*([\d.]+)", out)}
        res["decode_depth_curve"][name] = {"rows_tg128": rows, "rc": rc, "log": lp, "bin": "gufo-f16-p0@d575e02", "reps": int(reps)}
        save()
# ---- step 2: llama-family decode by depth (verify bin) ----
def llama_decode():
    res.setdefault("decode_llama", {})
    depths = {"smol_iq2_m": [0, 512, 2048], "smol_iq1_s": [0, 512, 2048],
              "ministral_q4km": [0, 512, 2048, 8192, 24576]}
    for name, model in LLAMA.items():
        res["decode_llama"].setdefault(name, {})
        for d in depths[name]:
            if str(d) in res["decode_llama"][name]: continue
            vals = []
            for i in range(3):
                out, rc, lp = run(f"dec_{name}_d{d}_r{i}", [VERIFY, "bench", "-m", model, "-p", "512", "-n", "128", "-d", str(d), "-r", "1"], 900)
                m = re.findall(r"tg128 \(d\d+\)\s*\|\s*([\d.]+)", out)
                if m: vals.append(float(m[-1]))
            vals.sort()
            res["decode_llama"][name][str(d)] = {"tg128_runs": vals, "median": vals[len(vals)//2] if vals else None, "log_glob": f"logs/dec_{name}_d{d}_r*.log", "bin": "gufo-f16-verify@1266de51"}
            save()
# ---- step 3: prefill by length, all loadable ----
def prefill():
    res.setdefault("prefill", {})
    for name, model in ALL.items():
        res["prefill"].setdefault(name, {})
        for L in [512, 2048, 4096, 8192]:
            if str(L) in res["prefill"][name]: continue
            if name in QWEN or name == "zen_iq1_s":
                reps = "1" if name == "zen_f32" else "3"
                out, rc, lp = run(f"pp_{name}_{L}", [VERIFY, "bench", "-m", model, "-p", str(L), "-n", "1", "-d", "0", "-r", reps], 2400)
                m = re.findall(r"pp" + str(L) + r"(?:\s*\(d0\))?\s*\|\s*([\d.]+)", out)
                res["prefill"][name][str(L)] = {"pp_tps": float(m[-1]) if m else None, "rc": rc, "log": lp, "reps": int(reps)}
            else:
                vals = []
                for i in range(3):
                    out, rc, lp = run(f"pp_{name}_{L}_r{i}", [VERIFY, "bench", "-m", model, "-p", str(L), "-n", "1", "-d", "0", "-r", "1"], 1200)
                    m = re.findall(r"pp" + str(L) + r" \(d0\)\s*\|\s*([\d.]+)", out)
                    if m: vals.append(float(m[-1]))
                vals.sort()
                res["prefill"][name][str(L)] = {"pp_runs": vals, "median": vals[len(vals)//2] if vals else None, "log_glob": f"logs/pp_{name}_{L}_r*.log"}
            save()
# ---- step 4: greedy archive (loadable) + blocked probes ----
def greedy():
    res.setdefault("greedy", {})
    for name, model in ALL.items():
        if name in res["greedy"]: continue
        gp = os.path.join(GREEDY, name + ".txt")
        out, rc, lp = run(f"greedy_{name}", [VERIFY, "prompt", "-m", model, "-p", "The capital of France is", "--raw", "-t", "0", "-s", "42", "-n", "128", "--no-display-prompt"], 900)
        with open(gp, "w") as f: f.write(out)
        res["greedy"][name] = {"rc": rc, "file": gp, "sha256": sha256(gp), "log": lp}
        save()
    res.setdefault("blocked", {})
    for name, model in BLOCKED.items():
        if name in res["blocked"]: continue
        out, rc, lp = run(f"blocked_{name}", [VERIFY, "prompt", "-m", model, "-p", "The capital of France is", "--raw", "-t", "0", "-n", "8"], 600)
        err = [ln for ln in out.splitlines() if "Error" in ln or "refused" in ln or "not supported" in ln]
        res["blocked"][name] = {"rc": rc, "log": lp, "error_lines": err[:4]}
        save()
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "curves"): depth_curves()
    if which in ("all", "llama"): llama_decode()
    if which in ("all", "prefill"): prefill()
    if which in ("all", "greedy"): greedy()
    print("BASELINE_RUN_DONE " + which, flush=True)
