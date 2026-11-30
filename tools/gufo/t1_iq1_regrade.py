#!/usr/bin/env python3
"""IQ1_S expanded-battery re-grade (re-open criterion of the T1 second tranche).

Original grade (t1_iq1_gate.py, 3 prompts x 48 tokens): NOT CLEAN -- P1
candidate fell into a tighter word-level loop than the reference (unique
ratio 0.286 vs 0.421, one 3-gram x5). Re-open criterion, verbatim: re-grade
on an expanded battery (>=8 prompts, 128 tokens) -- if the candidate's
repetition-class share matches the reference's own share across the
battery, the grade revises to COHERENCE-FAITHFUL.

This harness keeps the original scorer and invocation shapes EXACTLY
(score() copied verbatim from t1_iq1_gate.py; llama-completion -no-cnv
-ngl 0 greedy seed 42 raw prompts; Gufo serve side instance, temp 0) and
only widens the battery to 10 prompts x 128 tokens. The original three
prompts stay verbatim (P1/P2/P3) for continuity. Loop tightness is
quantified the tranche's way (unique ratio, top 3-gram count) on every row.
Teacher-forcing evidence = candidate greedy top-1 margin (evidence only;
the >=95% band does not apply to sub-2-bit rungs, T3 law). Token-exactness
is not demanded (D-01).
"""
from __future__ import annotations
import argparse, json, re, subprocess, sys, time
from collections import Counter
import urllib.request
from pathlib import Path

BATTERY = [
    ("P1_factual", "factual", "The capital of France is"),
    ("P2_prose", "prose continuation", "The old lighthouse stood on the rocky shore, and every night"),
    ("P3_structured", "structured/JSON", 'Write a JSON object with the keys "city" and "country" for the capital of France. JSON:'),
    ("P4_code", "code", "Write a Python function that adds two numbers and returns the result.\n\ndef add(a, b):\n    return"),
    ("P5_dialogue", "dialogue", "Alice: Have you been to the market today?\nBob: Yes, I bought bread and cheese.\nAlice: Did you see Marta there?\nBob:"),
    ("P6_instruction", "instruction", "Explain in simple steps how to make a cup of tea. Step 1:"),
    ("P7_list", "list/enumeration", "List five common fruits and give one sentence about each:\n1. Apple -"),
    ("P8_reasoning", "reasoning sketch", "A train travels 60 miles in 1.5 hours. What is its average speed? Reasoning: distance = 60 miles, time = 1.5 hours, so speed ="),
    ("P9_factual_technical", "factual", "Photosynthesis is the process by which green plants"),
    ("P10_prose2", "prose continuation", "The letter arrived on a Tuesday morning, and when Marta opened it she"),
]
WORDS = set("the of and a an in is was were has have had paris france city country capital old lighthouse stood rocky shore every night roman empire history spans many centuries trade routes connected distant provinces law shaped legal systems europe for generations after fall western fifth century json object keys write".split())

def score(text, prompt):
    if any(ord(c) == 0xFFFD or (ord(c) < 32 and c not in '\n\t') for c in text):
        return "FAIL_GARBAGE_CHARS"
    letters = sum(c.isalpha() for c in text); total = max(1, len(text))
    if total > 0 and letters / total < 0.5:
        return "FAIL_NON_ALPHA"
    if prompt.strip() and prompt.strip() in text.strip()[:len(prompt) + 8]:
        return "FAIL_PROMPT_ECHO"
    words = re.findall(r"[A-Za-z']+", text)
    if len(words) < 8:
        return "FAIL_TOO_SHORT"
    run = 1; maxrun = 1
    for a, b in zip(words, words[1:]):
        run = run + 1 if a.lower() == b.lower() else 1; maxrun = max(maxrun, run)
    uniq = len(set(w.lower() for w in words)) / len(words)
    if maxrun >= 4 or uniq < 0.35:
        return "FAIL_REPETITION_LOW_DIVERSITY"
    gib = sum(1 for w in words if len(w) >= 4 and not any(v in w.lower() for v in 'aeiou')) / max(1, sum(1 for w in words if len(w) >= 4))
    if gib > 0.5:
        return "FAIL_GIBBERISH_WORDS"
    return "PASS"

def metrics(text):
    words = [w.lower() for w in re.findall(r"[A-Za-z']+", text)]
    if not words: return {"words": 0, "unique_ratio": None, "top_3gram": None, "top_3gram_count": 0}
    grams = Counter(tuple(words[i:i+3]) for i in range(len(words)-2)) if len(words) >= 3 else Counter()
    top, cnt = (grams.most_common(1)[0] if grams else (None, 0))
    return {"words": len(words), "unique_ratio": round(len(set(words))/len(words), 3),
            "top_3gram": " ".join(top) if top else None, "top_3gram_count": cnt}

def run(cmd, timeout=1200):
    t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return {"cmd": cmd, "rc": r.returncode, "stdout": r.stdout[-12000:], "stderr": r.stderr[-4000:], "wall_s": round(time.time()-t, 2)}

class Serve:
    def __init__(self, args):
        self.args = args; self.proc = None
        self.log = Path(args.out) / "serve-IQ1_S-regrade.log"
        self.base = f"http://{args.host}:{args.port}"
    def __enter__(self):
        cmd = [self.args.gufo, "serve", "llm", "-m", str(Path(self.args.model_dir) / "zen-4b.i1-IQ1_S.gguf"),
               "-i", self.args.host, "-p", str(self.args.port), "-t", "0", "-s", "0"]
        self.logf = open(self.log, "w")
        self.proc = subprocess.Popen(cmd, stdout=self.logf, stderr=subprocess.STDOUT, text=True)
        deadline = time.time() + 300
        while time.time() < deadline:
            if self.proc.poll() is not None: break
            try:
                with urllib.request.urlopen(self.base + "/v1/models", timeout=5) as r:
                    if r.status == 200: return self
            except Exception: time.sleep(2)
        tail = self.log.read_text()[-3000:] if self.log.exists() else ""
        raise RuntimeError(f"serve did not come up (rc={self.proc.poll()}): {tail}")
    def __exit__(self, *a):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try: self.proc.wait(timeout=30)
            except Exception: self.proc.kill()
        if getattr(self, 'logf', None): self.logf.close()
    def post(self, path, body, timeout=1200):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=timeout)

def completions(sv, prompt, n):
    body = {"prompt": prompt, "max_tokens": n, "temperature": 0, "logprobs": 20}
    with sv.post("/v1/completions", body) as r: return json.loads(r.read())

def tf_evidence(got):
    try:
        lp = got["choices"][0]["logprobs"]; tops = lp["top_logprobs"]
    except Exception: return {"available": False}
    gaps = []
    for top in tops:
        if not top: continue
        vals = sorted(top.values(), reverse=True)
        if len(vals) >= 2: gaps.append(round(vals[0]-vals[1], 4))
    gaps.sort()
    return {"available": True, "positions": len(gaps), "median_top1_margin": gaps[len(gaps)//2] if gaps else None,
            "note": "candidate greedy top-1 margin per position (evidence only; >=95% band does not apply to sub-2-bit rungs)"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gufo", default="/home/volmarr/src/gufo-integrate/build/gpu-test/gufo")
    ap.add_argument("--model-dir", default="/home/volmarr/src/t3-fixtures/zen")
    ap.add_argument("--llama-completion", default="/home/volmarr/llama.cpp-build/build/bin/llama-completion")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=18511)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=128)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    rec = {"gate": "IQ1_S expanded-battery re-grade (T3 measure; re-open criterion of T1 second tranche)",
           "rung": "IQ1_S", "artifact": "zen-4b.i1-IQ1_S.gguf",
           "artifact_sha256": "ca06b6096738974d60eb2824727806c2cd86d60faf6be443044c6aebce3ba413",
           "census": "398 tensors: IQ1_S x176, IQ2_XXS x36, Q4_K x36, Q2_K x4, Q5_K x1, F32 x145 (gguf_hist.py, re-verified this run)",
           "oracle_backend": "llama.cpp CPU llama-completion -no-cnv -ngl 0, greedy, seed 42, raw prompts",
           "candidate_backend": "Gufo serve (HIP, dense Qwen3 path, integrated build 84d6f553), POST /v1/completions, temperature 0, side instance port 18511 torn down after",
           "tokens_per_prompt": args.n, "rows": []}
    model = str(Path(args.model_dir) / "zen-4b.i1-IQ1_S.gguf")
    with Serve(args) as sv:
        for pid, kind, prompt in BATTERY:
            rr = run([args.llama_completion, "-m", model, "-p", prompt, "-n", str(args.n), "--temp", "0", "--seed", "42", "-ngl", "0", "-no-cnv", "--no-display-prompt", "--simple-io"], timeout=1200)
            out = rr["stdout"]; ref = out[len(prompt):] if out.startswith(prompt) else out
            got = completions(sv, prompt, args.n); cand = got["choices"][0]["text"]
            row = {"prompt_id": pid, "kind": kind, "prompt": prompt, "oracle_backend": rec["oracle_backend"],
                   "reference_text": ref, "reference_class": score(ref, prompt), "reference_metrics": metrics(ref), "reference_rc": rr["rc"],
                   "candidate_text": cand, "candidate_class": score(cand, prompt), "candidate_metrics": metrics(cand),
                   "tf_evidence": tf_evidence(got)}
            row["new_failure_class"] = row["candidate_class"].startswith("FAIL") and row["candidate_class"] != row["reference_class"]
            rec["rows"].append(row)
            print(pid, kind, "ref:", row["reference_class"], row["reference_metrics"], "cand:", row["candidate_class"], row["candidate_metrics"], flush=True)
    rep = "FAIL_REPETITION_LOW_DIVERSITY"
    rec["summary"] = {"prompts": len(rec["rows"]),
        "reference_repetition_share": sum(1 for r in rec["rows"] if r["reference_class"]==rep)/len(rec["rows"]),
        "candidate_repetition_share": sum(1 for r in rec["rows"] if r["candidate_class"]==rep)/len(rec["rows"]),
        "rows_with_new_failure_class": [r["prompt_id"] for r in rec["rows"] if r["new_failure_class"]]}
    f = Path(args.out) / "regrade-IQ1_S-expanded.json"; f.write_text(json.dumps(rec, indent=2)); print("wrote", f)
    print(json.dumps(rec["summary"], indent=1)); return 0

if __name__ == "__main__": sys.exit(main())
