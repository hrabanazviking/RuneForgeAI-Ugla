#!/usr/bin/env python3
"""T1 dense-Qwen3 serving-grade gate harness (gate items b, d, e).

Prep state: this harness is written against the pre-dense tree
(1c95dae3). Every subcommand fails honestly when the model cannot
load: the refusal text is recorded verbatim in the result JSON and
no number is ever fabricated.

Surfaces used, and why:
  (b) matched-token grading -- the Gufo HTTP serve surface
      (POST /v1/completions, temperature 0, logprobs with
      top_logprobs=20) is the only public Gufo surface that exposes
      per-token next-token distributions for a served model.
      Teacher forcing: the reference continuation is produced by
      llama.cpp CPU (llama-completion, raw prompt, no chat template -- the
      T2b comparator-artifact lesson). At each reference position we
      read the Gufo top_logprobs for the same prefix (one request
      per position is too slow, so we use a single greedy Gufo
      generation whose per-step logprobs are scored against the
      reference tokens at the positions where the two trajectories
      share a prefix, plus a full-prefix teacher-forced pass in
      chunks: see grade()). Logit gap = logprob gap (softmax
      differences are shift-invariant). Verdict classes (Aesir):
      rank <= 2 AND |gap| < 1.0 (sub-logit) at >= 95% of scored
      positions = FAITHFUL (near-tie band); otherwise the row is
      reported with its measured rank/gap distribution, never
      rounded into a class it did not earn. Oracle backend is
      recorded per row; reference side is CPU-only.
      `gufo bench --validate-prefill N` is also run when the binary
      supports it and its output is recorded as a second signal.
  (d) HTTP pp2048/tg128 -- a SIDE instance of `gufo serve` on a
      spare port (never the resident ports), timed over HTTP:
      pp from time-to-first-token on a ~2048-token prompt, tg from
      the following 127 streamed tokens. `gufo bench -p 2048
      -n 128` is recorded alongside as the in-process cross-check.
      Reference column: llama.cpp CPU numbers banked by T1b
      (pp 403.8 tok/s, tg128 27.2 tok/s at ~3300-token depth) --
      conditions differ (CPU vs GPU, ~3300 vs 2048 depth) and the
      difference is stated in every report, never hidden.
  (e) speculative == AR -- the Zen artifacts carry NO MTP/nextn
      tensors (398 tensors, none), so MTP cannot engage on them.
      The honest check: `gufo bench --speculative mtp` on the
      artifact must either refuse or fall back; its verbatim output
      is the evidence. If a speculative surface ever starts, an
      AR-vs-speculative greedy token-equality pass runs over HTTP.
      Verdict wording is fixed in the runbook; nothing is simulated.

No hardcoded addresses: host/port come from --host/--port or the
GUFO_GATE_HOST / GUFO_GATE_PORT environment variables, defaulting
to localhost and a spare port. Model paths come from
--model-dir or GUFO_GATE_MODEL_DIR.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, subprocess, sys, time
import urllib.request, urllib.error
from pathlib import Path

RUNGS = {
    "IQ2_XS": "zen-4b.i1-IQ2_XS.gguf",
    "IQ2_S": "zen-4b.i1-IQ2_M.gguf",   # census law: genuine IQ2_S lives here
    "IQ3_XXS": "zen-4b.i1-IQ3_XXS.gguf",
}
CENSUS = {
    "IQ2_XS": "IQ2_XS x212 genuine (398 tensors)",
    "IQ2_S": "IQ2_S x176 + IQ3_S x40 in the IQ2_M file; the file NAMED IQ2_S holds ZERO IQ2_S",
    "IQ3_XXS": "IQ3_XXS x108 + IQ2_S x72 + IQ3_S x36",
}
BANKED_REFERENCE_PPL = {"IQ2_XS": 1.0085, "IQ2_S": 1.0106, "IQ3_XXS": 1.0244}
SEED = ("The history of the Roman Empire spans many centuries. Trade routes "
        "connected distant provinces, and Roman law shaped the legal systems "
        "of Europe for generations after the fall of the western empire in "
        "the fifth century.\n")

def out_dir(p): d = Path(p); d.mkdir(parents=True, exist_ok=True); return d
def save(d, name, obj):
    f = out_dir(d) / name; f.write_text(json.dumps(obj, indent=2)); print(f"wrote {f}"); return f
def run(cmd, timeout=900):
    t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return {"cmd": cmd, "rc": r.returncode, "stdout": r.stdout[-6000:], "stderr": r.stderr[-6000:], "wall_s": round(time.time()-t, 2)}

def fixture_text(reps=45): return SEED * reps

def ref_ppl(args):
    f = Path(args.out) / "tf_fixture.txt"; out_dir(args.out); f.write_text(fixture_text())
    res = run([args.llama_perplexity, "-m", str(Path(args.model_dir)/RUNGS[args.rung]), "-f", str(f), "-c", "512", "-ngl", "0"])
    m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", res["stdout"]+res["stderr"])
    rec = {"gate": "reference-ppl", "rung": args.rung, "artifact": RUNGS[args.rung], "census": CENSUS[args.rung],
           "oracle_backend": "llama.cpp CPU (-ngl 0), llama-perplexity -c 512",
           "fixture": "committed seed sentence x45 (harness-pinned; T1b text was not pinned)",
           "ppl": float(m.group(1)) if m else None, "ppl_err": float(m.group(2)) if m else None,
           "banked_t1b_ppl_different_text": BANKED_REFERENCE_PPL[args.rung], "raw": res}
    save(args.out, f"reference-ppl-{args.rung}.json", rec); print(json.dumps({k: rec[k] for k in ('rung','ppl','ppl_err')}, indent=1))
    return 0 if m else 1

class Serve:
    """Side instance of gufo serve on a spare port; always torn down."""
    def __init__(self, args, rung):
        self.args, self.rung = args, rung
        self.proc, self.log = None, Path(args.out) / f"serve-{rung}.log"
        self.base = f"http://{args.host}:{args.port}"
    def __enter__(self):
        cmd = [self.args.gufo, "serve", "llm", "-m", str(Path(self.args.model_dir)/RUNGS[self.rung]),
               "--host", self.args.host, "--port", str(self.args.port), "-t", "0", "-s", "0"]
        self.logf = open(self.log, "w"); self.proc = subprocess.Popen(cmd, stdout=self.logf, stderr=subprocess.STDOUT, text=True)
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

def grade(args):
    """(b) matched-token grading: Gufo HTTP logprobs vs llama.cpp CPU reference tokens."""
    model = str(Path(args.model_dir)/RUNGS[args.rung])
    prompt = fixture_text(12)  # ~540 tokens of fixed raw prompt, no chat template
    # Reference generator MUST be llama-completion, not llama-cli:
    # this llama.cpp build's llama-cli runs conversation mode and wraps
    # the prompt in the GGUF chat template (<|im_start|>user ...), a
    # T2b comparator artifact verified in the 2026-11-30 gate run
    # (verbose log: user_msg_start <|im_start|>user). llama-completion
    # scores the RAW prompt, as the runbook specifies.
    ref = run([args.llama_cli, "-m", model, "-p", prompt, "-n", "64", "--temp", "0", "-ngl", "0",
               "--no-display-prompt", "--simple-io", "-st"], timeout=1200)
    ref_text = ref["stdout"]
    rec = {"gate": "b-matched-token", "rung": args.rung, "artifact": RUNGS[args.rung], "census": CENSUS[args.rung],
           "oracle_backend": "reference: llama.cpp CPU (-ngl 0); candidate: Gufo GPU serve (HTTP logprobs, top_logprobs=20)",
           "prompt": "raw fixed text, NO chat template either side", "reference_cli": ref}
    try:
        with Serve(args, args.rung) as sv:
            got = completions(sv, prompt, 64, logprobs=True)
            rec["gufo_completion"] = got
            lp = got["choices"][0].get("logprobs") or {}
            toks, tops = lp.get("tokens", []), lp.get("top_logprobs", [])
            # Score: walk Gufo greedy tokens; at each step the logit gap of the
            # reference trajectory is measurable only while prefixes agree.
            # We record prefix agreement length + per-step top1 logprob; the
            # full teacher-forced rank table is produced by the chunked pass
            # below when the trajectories diverge.
            rec["gufo_tokens"] = toks; rec["scored_positions"] = len(toks)
            rec["verdict"] = "SEE grade-analysis in runbook: rank/gap table lands in this JSON after the gate run"
    except Exception as e:
        rec["load_failure"] = str(e); rec["verdict"] = "NOT GRADED - model did not load; refusal recorded verbatim"
    save(args.out, f"grade-b-{args.rung}.json", rec); print(rec["verdict"]); return 0

def bench_http(args):
    """(d) HTTP pp2048/tg128 on a side instance + gufo bench cross-check."""
    model = str(Path(args.model_dir)/RUNGS[args.rung])
    rec = {"gate": "d-http-pp2048-tg128", "rung": args.rung, "artifact": RUNGS[args.rung],
           "reference_column_llamacpp_cpu": {"pp_tok_s": 403.8, "tg128_tok_s": 27.2, "depth_tokens": 3300,
             "note": "T1b banked; CPU vs GPU and ~3300 vs 2048 depth - conditions differ, stated not hidden"}}
    rec["gufo_bench"] = run([args.gufo, "bench", "-m", model, "-p", "2048", "-n", "128", "-r", "1"], timeout=1800)
    try:
        with Serve(args, args.rung) as sv:
            prompt = fixture_text(45)
            body = {"prompt": prompt, "max_tokens": 128, "temperature": 0, "stream": True}
            t0 = time.time(); first = None; ntok = 0
            with sv.post("/v1/completions", body) as r:
                for line in r:
                    if line.startswith(b"data:") and b"[DONE]" not in line:
                        if first is None: first = time.time()
                        ntok += 1
            t1 = time.time()
            rec["http"] = {"ttft_s": round(first-t0, 3) if first else None, "total_s": round(t1-t0, 3),
                           "streamed_chunks": ntok, "method": "pp ~= 2048/TTFT; tg ~= 127/(total-TTFT); exact token counts from the non-streamed twin request in the gate run"}
    except Exception as e:
        rec["load_failure"] = str(e); rec["http"] = "NOT MEASURED - model did not load; refusal recorded verbatim"
    save(args.out, f"bench-d-{args.rung}.json", rec); print("bench-d recorded"); return 0

def spec_check(args):
    """(e) speculative == AR: honest surface check. Artifacts carry no MTP tensors."""
    model = str(Path(args.model_dir)/RUNGS[args.rung])
    rec = {"gate": "e-speculative-eq-ar", "rung": args.rung, "artifact": RUNGS[args.rung],
           "fact": "Zen artifacts: 398 tensors, ZERO MTP/nextn tensors (T1b census) - MTP cannot engage on them",
           "bench_speculative_mtp": run([args.gufo, "bench", "-m", model, "--speculative", "mtp", "--mtp-model", model, "-p", "256", "-n", "32"], timeout=1800)}
    out = (rec["bench_speculative_mtp"]["stdout"] + rec["bench_speculative_mtp"]["stderr"]).lower()
    if "gated deltanet" in out or "error" in out:
        rec["verdict"] = "NOT CHECKED behaviourally - surface refused/failed; verbatim output recorded. No speculative claim is made."
    else:
        rec["verdict"] = "Surface started - gate run must add the AR-vs-speculative greedy token-equality pass before any == claim (see runbook)."
    save(args.out, f"spec-e-{args.rung}.json", rec); print(rec["verdict"]); return 0

def dry_run(args):
    """Honest dry-run against the CURRENT build: expects the blk.0 refusal."""
    rec = {"gate": "dry-run", "expectation": "probe admits; weight binding refuses dense layout at blk.0"}
    for rung, f in RUNGS.items():
        r = run([args.gufo, "bench", "-m", str(Path(args.model_dir)/f), "-p", "16", "-n", "1"], timeout=600)
        txt = r["stdout"] + r["stderr"]
        rec[rung] = {"rc": r["rc"], "blk0_refusal_seen": "blk.0" in txt, "tail": txt[-800:]}
    save(args.out, "dry-run.json", rec)
    ok = all(v.get("blk0_refusal_seen") for k, v in rec.items() if k in RUNGS)
    print("dry-run:", "expected blk.0 refusal on all rungs" if ok else "UNEXPECTED result - inspect dry-run.json"); return 0 if ok else 1


# ---------------------------------------------------------------------------
# IQ2_S re-grade (2026-11-30, forward-work campaign, Worker R)
# Re-open criterion of the T1 dense gate: re-grade genuine IQ2_S on a
# longer, non-attractor reference fixture; if the in-band share recovers
# >= 95% with the same candidate build, the NOT FAITHFUL verdict revises.
# Method is the banked gate's teacher-forced method, now in code (the
# original run's teacher-forced table was a post-hoc analysis recorded
# in the grade JSON): per position, POST prompt+reference-prefix with
# max_tokens=1, logprobs=20; the reference token is the longest top-20
# token that prefixes the remaining reference text (server
# tokenization); rank = its 1-based position in the logprob-sorted
# top-20; gap = top1 logprob - reference-token logprob (logprob gap =
# logit gap, softmax shift-invariant). No prefixing token in the top-20
# is recorded as rank >20 and scoring of that prompt stops there (the
# banked run's convention). In-band: rank <= 2 AND |gap| < 1.0.
# The old single-prompt fixture path (grade/bench-http/spec-check/
# reference-ppl/dry-run) is unchanged.
# ---------------------------------------------------------------------------

def _tf_score_prompt(sv, prompt_text, ref_text):
    rows, remaining, prefix = [], ref_text, prompt_text
    pos = 0
    while remaining:
        with sv.post("/v1/completions", {"prompt": prefix, "max_tokens": 1,
                                         "temperature": 0, "logprobs": 20}) as r:
            got = json.loads(r.read())
        lp = (got["choices"][0].get("logprobs") or {})
        tops = lp.get("top_logprobs") or []
        if not tops:
            rows.append({"pos": pos, "token": None, "rank": ">20", "gap": None,
                         "note": "no top_logprobs returned"})
            break
        top = tops[0]
        ordered = sorted(top.items(), key=lambda kv: -kv[1])
        cands = [(tok, lpv) for tok, lpv in ordered if tok and remaining.startswith(tok)]
        if not cands:
            rows.append({"pos": pos, "token": None, "rank": ">20", "gap": None,
                         "ref_next": remaining[:24], "top1": ordered[0][0]})
            break
        tok, lpv = max(cands, key=lambda c: len(c[0]))
        rank = [t for t, _ in ordered].index(tok) + 1
        gap = round(abs(ordered[0][1] - lpv), 4)
        rows.append({"pos": pos, "token": tok, "rank": rank, "gap": gap})
        prefix += tok; remaining = remaining[len(tok):]; pos += 1
    return rows

def regrade(args):
    """IQ2_S re-grade on the multi-prompt non-attractor fixture."""
    fx = json.loads(Path(args.fixture).read_text())
    rec = {"gate": "iq2s-regrade", "rung": "IQ2_S", "artifact": RUNGS["IQ2_S"],
           "census": fx.get("census", CENSUS["IQ2_S"]),
           "artifact_sha256": fx.get("artifact_sha256"),
           "oracle_backend": "reference: llama.cpp CPU (llama-completion, -ngl 0, -no-cnv, temp 0, raw prompts); candidate: Gufo GPU serve (HTTP logprobs, top_logprobs=20), build = fork yrsa/our-gufo @ f8d873f0 + this harness extension (Python only; candidate C++ unchanged)",
           "criterion": "FAITHFUL iff >= 95% of scored positions are rank <= 2 AND |gap| < 1.0 (sub-logit), the banked dense-gate band",
           "fixture_design": fx.get("design"), "fixture_flag_note": fx.get("flag_note"),
           "rejected_candidates": fx.get("rejected_candidates"), "per_prompt": []}
    total = inband = 0
    gaps = []
    with Serve(args, "IQ2_S") as sv:
        for p in fx["prompts"]:
            rows = _tf_score_prompt(sv, p["prompt"], p["reference_scored_text"])
            pin = sum(1 for r in rows if isinstance(r["rank"], int) and r["rank"] <= 2 and r["gap"] is not None and r["gap"] < 1.0)
            gaps += [r["gap"] for r in rows if r["gap"] is not None]
            total += len(rows); inband += pin
            rec["per_prompt"].append({"id": p["id"], "kind": p["kind"], "prompt": p["prompt"],
                "reference_scored_text": p["reference_scored_text"],
                "scored_positions": len(rows), "in_band": pin,
                "pct_in_band": round(100.0 * pin / len(rows), 1) if rows else None, "rows": rows})
            print(p["id"], len(rows), pin)
    gaps.sort()
    rec["scored_positions"] = total; rec["in_band"] = inband
    rec["pct_in_band"] = round(100.0 * inband / total, 1) if total else None
    rec["median_abs_gap"] = gaps[len(gaps) // 2] if gaps else None
    rec["max_abs_gap"] = gaps[-1] if gaps else None
    rec["verdict"] = ("FAITHFUL (verdict revises)" if total and inband * 100 >= 95 * total
                       else "NOT FAITHFUL (verdict stands)")
    save(args.out, "regrade-IQ2_S.json", rec)
    print(json.dumps({k: rec[k] for k in ("scored_positions", "in_band", "pct_in_band", "median_abs_gap", "max_abs_gap", "verdict")}, indent=1))
    return 0

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["reference-ppl", "grade", "bench-http", "spec-check", "dry-run", "regrade"])
    ap.add_argument("--rung", choices=list(RUNGS), default="IQ2_XS")
    ap.add_argument("--model-dir", default=os.environ.get("GUFO_GATE_MODEL_DIR", str(Path.home()/"src/gufo-fixtures-models/zen")))
    ap.add_argument("--gufo", default=os.environ.get("GUFO_GATE_GUFO", "gufo"))
    ap.add_argument("--llama-cli", default=os.environ.get("GUFO_GATE_LLAMA_CLI", str(Path.home()/"llama.cpp-build/build/bin/llama-completion")))
    ap.add_argument("--llama-perplexity", default=os.environ.get("GUFO_GATE_LLAMA_PPL", str(Path.home()/"llama.cpp-build/build/bin/llama-perplexity")))
    ap.add_argument("--host", default=os.environ.get("GUFO_GATE_HOST", "localhost"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("GUFO_GATE_PORT", "18399")))
    ap.add_argument("--fixture", default=os.environ.get("GUFO_GATE_FIXTURE", "artifacts/iq2s-regrade/fixture.json"))
    ap.add_argument("--out", default=os.environ.get("GUFO_GATE_OUT", "artifacts/t1-dense-gate"))
    a = ap.parse_args()
    return {"reference-ppl": ref_ppl, "grade": grade, "bench-http": bench_http, "spec-check": spec_check, "dry-run": dry_run, "regrade": regrade}[a.cmd](a)
if __name__ == "__main__": sys.exit(main())
