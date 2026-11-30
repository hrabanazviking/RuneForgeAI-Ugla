#!/usr/bin/env python3
"""Dense Qwen3 shape-widening gate harness (2026-11-30, Worker W).

Per size class, on a pinned real GGUF:
  references  llama.cpp CPU greedy continuations (llama-completion, RAW
              prompts, -ngl 0, -no-cnv -- the raw-oracle rule) for the
              iq2s-regrade-v1 fixture prompts (prompts reused; references
              are generated fresh per model, since references are
              model-specific).
  grade       teacher-forced matched-token scoring over a Gufo side
              instance (HTTP /v1/completions, temp 0, logprobs 20), the
              banked dense-gate method: rank <= 2 AND |gap| < 1.0 is
              in-band; FAITHFUL iff >= 95% of scored positions in band.
              Oracle backend recorded per row in the output JSON.
  bench       in-process `gufo bench -p 2048 -n 128 -r 3` (warm).
  http        streamed + non-streamed spot check on the side instance.
The side instance binds a spare port only and is always torn down.
"""
import argparse, json, subprocess, sys, time, urllib.request
from pathlib import Path

def run(cmd, timeout=1800):
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return {"cmd": cmd, "rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr,
            "wall_s": round(time.time() - t0, 2)}

class Serve:
    def __init__(self, gufo, model, host, port, log_path):
        self.gufo, self.model, self.host, self.port = gufo, model, host, port
        self.log_path = Path(log_path); self.proc = None
        self.base = f"http://{host}:{port}"
    def __enter__(self):
        self.logf = open(self.log_path, "w")
        self.proc = subprocess.Popen([self.gufo, "serve", "llm", "-m", self.model,
            "--host", self.host, "--port", str(self.port), "-t", "0", "-s", "0"],
            stdout=self.logf, stderr=subprocess.STDOUT, text=True)
        deadline = time.time() + 600
        while time.time() < deadline:
            if self.proc.poll() is not None: break
            try:
                with urllib.request.urlopen(self.base + "/v1/models", timeout=5) as r:
                    if r.status == 200: return self
            except Exception: time.sleep(2)
        tail = self.log_path.read_text()[-3000:] if self.log_path.exists() else ""
        raise RuntimeError(f"serve did not come up (rc={self.proc.poll()}): {tail}")
    def __exit__(self, *a):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try: self.proc.wait(timeout=30)
            except Exception: self.proc.kill()
        if getattr(self, "logf", None): self.logf.close()
    def post(self, path, body, timeout=1200):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=timeout)

def tf_score_prompt(sv, prompt_text, ref_text):
    rows, remaining, prefix, pos = [], ref_text, prompt_text, 0
    while remaining:
        with sv.post("/v1/completions", {"prompt": prefix, "max_tokens": 1,
                                         "temperature": 0, "logprobs": 20}) as r:
            got = json.loads(r.read())
        lp = got["choices"][0].get("logprobs") or {}
        tops = lp.get("top_logprobs") or []
        if not tops:
            rows.append({"pos": pos, "token": None, "rank": ">20", "gap": None,
                         "note": "no top_logprobs returned"}); break
        ordered = sorted(tops[0].items(), key=lambda kv: -kv[1])
        cands = [(t, v) for t, v in ordered if t and remaining.startswith(t)]
        if not cands:
            rows.append({"pos": pos, "token": None, "rank": ">20", "gap": None,
                         "ref_next": remaining[:24], "top1": ordered[0][0]}); break
        tok, lpv = max(cands, key=lambda c: len(c[0]))
        rank = [t for t, _ in ordered].index(tok) + 1
        rows.append({"pos": pos, "token": tok, "rank": rank,
                     "gap": round(abs(ordered[0][1] - lpv), 4)})
        prefix += tok; remaining = remaining[len(tok):]; pos += 1
    return rows

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gufo", required=True)
    ap.add_argument("--llama-completion", default=str(Path.home() / "llama.cpp-build/build/bin/llama-completion"))
    ap.add_argument("--fixture", default="docs/internal/models/qwen3.8-27b/iq2s-regrade/fixture.json")
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--ref-tokens", type=int, default=64)
    ap.add_argument("--port", type=int, default=18499)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fx = json.loads(Path(a.fixture).read_text())
    prompts = fx["prompts"][:a.prompts]
    rec = {"gate": "dense-shape-widening", "label": a.label, "model": a.model,
           "oracle_backend": "reference: llama.cpp CPU (llama-completion, -ngl 0, -no-cnv, --temp 0, RAW prompts); candidate: Gufo GPU serve (HTTP logprobs, top_logprobs=20)",
           "criterion": "FAITHFUL iff >= 95% of scored positions rank <= 2 AND |gap| < 1.0",
           "fixture_prompts_from": "iq2s-regrade-v1 (prompts only; references generated fresh on this model)"}
    # 1) in-process bench (warm, -r 3)
    rec["gufo_bench_pp2048_tg128_r3"] = run([a.gufo, "bench", "-m", a.model, "-p", "2048", "-n", "128", "-r", "3"], timeout=3600)
    print("bench done", rec["gufo_bench_pp2048_tg128_r3"]["rc"], flush=True)
    # 2) references per prompt (CPU oracle)
    refs = []
    for p in prompts:
        r = run([a.llama_completion, "-m", a.model, "-p", p["prompt"], "-n", str(a.ref_tokens),
                 "--temp", "0", "-ngl", "0", "-no-cnv", "--no-display-prompt", "--simple-io", "-st"], timeout=3600)
        refs.append({"id": p["id"], "kind": p["kind"], "prompt": p["prompt"],
                     "reference_text": r["stdout"], "ref_rc": r["rc"], "ref_wall_s": r["wall_s"]})
        print("ref", p["id"], r["rc"], len(r["stdout"]), flush=True)
    rec["references"] = refs
    # 3) grade + HTTP spot check on a side instance
    total = inband = 0; gaps = []; per = []
    try:
        with Serve(a.gufo, a.model, a.host, a.port, out / f"serve-{a.label}.log") as sv:
            body = {"prompt": prompts[0]["prompt"], "max_tokens": 32, "temperature": 0}
            with sv.post("/v1/completions", body) as r:
                rec["http_spot_nonstreamed"] = json.loads(r.read())
            t0 = time.time(); first = None; ntok = 0
            req = urllib.request.Request(sv.base + "/v1/completions",
                data=json.dumps({"prompt": prompts[0]["prompt"], "max_tokens": 32, "temperature": 0, "stream": True}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1200) as r:
                for line in r:
                    if line.startswith(b"data:") and b"[DONE]" not in line:
                        if first is None: first = time.time()
                        ntok += 1
            rec["http_spot_streamed"] = {"ttft_s": round(first - t0, 3) if first else None,
                                         "total_s": round(time.time() - t0, 3), "chunks": ntok}
            for rf in refs:
                ref_text = rf["reference_text"].rstrip("\n")
                rows = tf_score_prompt(sv, rf["prompt"], ref_text)
                pin = sum(1 for x in rows if isinstance(x["rank"], int) and x["rank"] <= 2 and x["gap"] is not None and x["gap"] < 1.0)
                gaps += [x["gap"] for x in rows if x["gap"] is not None]
                total += len(rows); inband += pin
                per.append({"id": rf["id"], "kind": rf["kind"], "scored_positions": len(rows),
                            "in_band": pin, "pct_in_band": round(100.0 * pin / len(rows), 1) if rows else None, "rows": rows})
                print("graded", rf["id"], len(rows), pin, flush=True)
    except Exception as e:
        rec["load_failure"] = str(e)
    gaps.sort()
    rec["per_prompt"] = per; rec["scored_positions"] = total; rec["in_band"] = inband
    rec["pct_in_band"] = round(100.0 * inband / total, 1) if total else None
    rec["median_abs_gap"] = gaps[len(gaps) // 2] if gaps else None
    rec["max_abs_gap"] = gaps[-1] if gaps else None
    rec["verdict"] = ("FAITHFUL" if total and inband * 100 >= 95 * total else
                      ("NOT GRADED - load failure recorded" if "load_failure" in rec else "NOT FAITHFUL"))
    (out / f"gate-{a.label}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec.get(k) for k in ("scored_positions", "in_band", "pct_in_band", "median_abs_gap", "max_abs_gap", "verdict")}, indent=1))
    return 0

if __name__ == "__main__":
    sys.exit(main())
