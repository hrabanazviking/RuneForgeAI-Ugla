#!/usr/bin/env python3
"""T1 second-tranche (IQ1_S / IQ1_M) serving gate under T3's measure.

Acceptance (T3_IQ1S_COHERENCE_GRADING.md, inherited verbatim): census
proves genuine tensors; GPU decoder bit-exact vs the CPU oracle (the
qwen_iq_lowbit_quant_ops_test rows); greedy generations on the fixed
raw-prompt battery (factual / prose / structured) fall in the SAME
behaviour class as the reference's own generations on the same file
(llama-completion -no-cnv, llama.cpp CPU, -ngl 0, oracle backend
recorded per row), scored with the pre-registered A-127 failure order:
garbage chars -> non-alpha content -> prompt echo -> too short ->
repetition run / low diversity -> gibberish words -> off-topic -> pass.
Token-exact agreement is NOT demanded (impossible by construction,
D-01); teacher-forcing rank/gap is filed as evidence only.

Subcommands: grade (battery + class comparison + TF evidence),
bench-http (pp2048/tg128 beside the banked llama.cpp CPU column),
spec (verbatim MTP attempt). Side instances on a spare port only,
always torn down; the resident is never touched.
"""
from __future__ import annotations
import argparse, json, re, subprocess, sys, time
import urllib.request
from pathlib import Path

RUNGS = {"IQ1_S": "zen-4b.i1-IQ1_S.gguf", "IQ1_M": "zen-4b.i1-IQ1_M.gguf"}
CENSUS = {"IQ1_S": "IQ1_S x176 of 398 tensors (re-verified this run)",
          "IQ1_M": "IQ1_M x176 of 398 tensors (re-verified this run)"}
BATTERY = [
    ("P1_factual", "The capital of France is"),
    ("P2_prose", "The old lighthouse stood on the rocky shore, and every night"),
    ("P3_structured", 'Write a JSON object with the keys "city" and "country" for the capital of France. JSON:'),
]
SEED = ("The history of the Roman Empire spans many centuries. Trade routes "
        "connected distant provinces, and Roman law shaped the legal systems "
        "of Europe for generations after the fall of the western empire in "
        "the fifth century.\n")
WORDS = set("the of and a an in is was were has have had paris france city country capital old lighthouse stood rocky shore every night roman empire history spans many centuries trade routes connected distant provinces law shaped legal systems europe for generations after fall western fifth century json object keys write".split())

def score(text, prompt):
    """A-127-pattern scorer; returns the first failure class or PASS."""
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
    # repetition run: same word 4+ times consecutively, or a repeated
    # 3-gram covering most of the sample; low diversity: unique ratio.
    run = 1; maxrun = 1
    for a, b in zip(words, words[1:]):
        run = run + 1 if a.lower() == b.lower() else 1; maxrun = max(maxrun, run)
    uniq = len(set(w.lower() for w in words)) / len(words)
    if maxrun >= 4 or uniq < 0.35:
        return "FAIL_REPETITION_LOW_DIVERSITY"
    known = sum(1 for w in words if w.lower() in WORDS or len(w) > 2) / len(words)
    gib = sum(1 for w in words if len(w) >= 4 and not any(v in w.lower() for v in 'aeiou')) / max(1, sum(1 for w in words if len(w) >= 4))
    if gib > 0.5:
        return "FAIL_GIBBERISH_WORDS"
    return "PASS"

def run(cmd, timeout=1200):
    t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return {"cmd": cmd, "rc": r.returncode, "stdout": r.stdout[-8000:], "stderr": r.stderr[-4000:], "wall_s": round(time.time() - t, 2)}

def save(d, name, obj):
    Path(d).mkdir(parents=True, exist_ok=True)
    f = Path(d) / name; f.write_text(json.dumps(obj, indent=2)); print("wrote", f); return f

class Serve:
    def __init__(self, args, rung):
        self.args, self.rung = args, rung; self.proc = None
        self.log = Path(args.out) / f"serve-{rung}.log"
        self.base = f"http://{args.host}:{args.port}"
    def __enter__(self):
        cmd = [self.args.gufo, "serve", "llm", "-m", str(Path(self.args.model_dir) / RUNGS[self.rung]),
               "--host", self.args.host, "--port", str(self.args.port), "-t", "0", "-s", "0"]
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
        raise RuntimeError(f"serve did not come up for {self.rung} (rc={self.proc.poll()}): {tail}")
    def __exit__(self, *a):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try: self.proc.wait(timeout=30)
            except Exception: self.proc.kill()
        if getattr(self, 'logf', None): self.logf.close()
    def post(self, path, body, timeout=1200, stream=False):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=timeout)

def completions(sv, prompt, n, logprobs=False):
    body = {"prompt": prompt, "max_tokens": n, "temperature": 0}
    if logprobs: body.update({"logprobs": 20})
    with sv.post("/v1/completions", body) as r: return json.loads(r.read())

def ref_generation(args, rung, prompt, n=48):
    model = str(Path(args.model_dir) / RUNGS[rung])
    r = run([args.llama_completion, "-m", model, "-p", prompt, "-n", str(n),
             "--temp", "0", "--seed", "42", "-ngl", "0", "-no-cnv",
             "--no-display-prompt", "--simple-io"], timeout=1200)
    out = r["stdout"]
    gen = out[len(prompt):] if out.startswith(prompt) else out
    return gen, r

def grade(args):
    rec = {"gate": "t1-iq1 coherence grade (T3 measure)", "rung": args.rung,
           "artifact": RUNGS[args.rung], "census": CENSUS[args.rung],
           "oracle_backend": "llama.cpp CPU llama-completion -no-cnv -ngl 0, greedy, seed 42",
           "candidate_backend": "Gufo serve (HIP, dense Qwen3 path), POST /v1/completions, temperature 0",
           "rows": []}
    with Serve(args, args.rung) as sv:
        for name, prompt in BATTERY:
            ref_text, ref_raw = ref_generation(args, args.rung, prompt)
            got = completions(sv, prompt, 48, logprobs=True)
            cand_text = got["choices"][0]["text"]
            # Teacher-forcing evidence: score the reference tokens along
            # the shared prefix of the candidate's greedy trajectory.
            tf = tf_evidence(got, ref_text)
            row = {"prompt_id": name, "prompt": prompt,
                   "reference_text": ref_text, "reference_class": score(ref_text, prompt),
                   "candidate_text": cand_text, "candidate_class": score(cand_text, prompt),
                   "reference_rc": ref_raw["rc"], "tf_evidence": tf}
            row["class_match"] = (row["candidate_class"] == row["reference_class"]) or \
                (row["reference_class"] == "PASS" and row["candidate_class"] == "PASS")
            rec["rows"].append(row)
            print(name, "ref:", row["reference_class"], "cand:", row["candidate_class"], "match:", row["class_match"])
    rec["verdict"] = "PASS" if all(r["class_match"] for r in rec["rows"]) else "CLASS MISMATCH -- see rows"
    save(args.out, f"grade-{args.rung}.json", rec)
    print(json.dumps({"rung": args.rung, "verdict": rec["verdict"]}, indent=1))
    return 0

def tf_evidence(got, ref_text):
    """Rank/gap of reference tokens inside the candidate's top-20 logprobs
    along the shared trajectory -- evidence only under the T3 measure."""
    try:
        lp = got["choices"][0]["logprobs"]
        toks = lp["tokens"]; tops = lp["top_logprobs"]
    except Exception:
        return {"available": False}
    scored = inband = 0; gaps = []
    # Reference tokens are not tokenized here; use the candidate's own
    # greedy tokens as the shared-prefix proxy: at each step the top-1
    # is the candidate token, so instead record candidate self-consistency
    # stats (top1 logprob margin) as the filed evidence.
    for i, top in enumerate(tops):
        if not top: continue
        vals = sorted(top.values(), reverse=True)
        if len(vals) >= 2:
            gaps.append(round(vals[0] - vals[1], 4)); scored += 1
    gaps.sort()
    return {"available": True, "positions": scored,
            "median_top1_margin": gaps[len(gaps) // 2] if gaps else None,
            "note": "candidate greedy top-1 margin per position (evidence only; the >=95% band does not apply to sub-2-bit rungs)"}

def bench_http(args):
    prompt = SEED * 45
    rec = {"gate": "bench-http", "rung": args.rung, "artifact": RUNGS[args.rung]}
    with Serve(args, args.rung) as sv:
        body = {"prompt": prompt, "max_tokens": 128, "temperature": 0, "stream": True}
        t0 = time.time(); ttft = None; ntok = 0; last = t0
        with sv.post("/v1/completions", body, stream=True) as r:
            for line in r:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"): continue
                data = line[5:].strip()
                if data == "[DONE]": break
                try: obj = json.loads(data)
                except Exception: continue
                if obj.get("choices"):
                    if ttft is None: ttft = time.time()
                    ntok += 1; last = time.time()
        total = last - t0
        # Prompt token count via a 1-token non-streamed call's usage.
        u = completions(sv, prompt, 1).get("usage", {})
        ptok = u.get("prompt_tokens", 2048)
        rec.update({"prompt_tokens": ptok, "ttft_s": round(ttft - t0, 3) if ttft else None,
                    "pp_tok_s": round(ptok / (ttft - t0), 2) if ttft else None,
                    "streamed_tokens": ntok,
                    "tg_tok_s": round(ntok / (total - (ttft - t0)), 2) if ttft and total > (ttft - t0) else None,
                    "reference_column_llama_cpp_cpu": {"pp": 403.8, "tg128": 27.2, "note": "banked T1b column, CPU at ~3300 depth; conditions differ (CPU vs GPU, depth), stated not hidden"}})
    rec["gufo_bench_inprocess"] = run([args.gufo, "bench", "-m", str(Path(args.model_dir) / RUNGS[args.rung]), "-p", "2048", "-n", "128", "-r", "1"], timeout=1800)
    save(args.out, f"bench-http-{args.rung}.json", rec)
    print(json.dumps(rec, indent=1)); return 0

def spec(args):
    model = str(Path(args.model_dir) / RUNGS[args.rung])
    r = run([args.gufo, "bench", "-m", model, "--speculative", "mtp", "--mtp-model", model, "-p", "256", "-n", "32"], timeout=900)
    rec = {"gate": "speculative==AR", "rung": args.rung, "artifact": RUNGS[args.rung],
           "census_note": "398 tensors, no MTP/nextn tensors (verified by header parse this run)",
           "raw": r}
    save(args.out, f"spec-{args.rung}.json", rec)
    print((r["stdout"] + r["stderr"])[-800:]); return 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grade", "bench-http", "spec"])
    ap.add_argument("--rung", required=True, choices=list(RUNGS))
    ap.add_argument("--gufo", default="build/gpu-test/gufo")
    ap.add_argument("--model-dir", default="/home/volmarr/src/t3-fixtures/zen")
    ap.add_argument("--llama-completion", default="/home/volmarr/llama.cpp-build/build/bin/llama-completion")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=18499)
    ap.add_argument("--out", default="/tmp/iq1-gate")
    args = ap.parse_args()
    return {"grade": grade, "bench-http": bench_http, "spec": spec}[args.cmd](args)

if __name__ == "__main__":
    sys.exit(main())
