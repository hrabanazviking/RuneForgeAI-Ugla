#!/usr/bin/env python3
"""W6 (MC9) M5 fixture generator — per W4_FIXTURE_RECON.md S3.

Synthetic survey-record text (house pattern, adapted from
~/src/gufo-sr8-soak/gen_prompt.py; license-clean, deterministic, no RNG).
Counting/truncation is done ONLY by the Gufo QwenTokenizer (GGUF-embedded,
vocab 248,320) through the w6_tok_tool harness (reference_probe
--tokenize-only pattern, GgufReader + CreateFromGguf only):
overshoot -> truncate TOKEN VECTOR -> append oracle tail tokens inside
the budget -> decode -> re-encode -> assert count == target exactly.
A separate `count` invocation re-encodes each written file from disk
as an independent verification. No engine run, no GPU work.
"""
import hashlib, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MC9 = os.path.dirname(HERE)
MODEL = "/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf"
TOK_TOOL = os.path.expanduser("~/src/gufo-q4-060/build/gpu-test/w6_tok_tool")
WORDS = ["AMBER","BASALT","CINDER","DUNE","EMBER","FJORD","GRANITE","HARROW",
         "IVORY","JUNIPER","KESTREL","LARCH","MAGNET","NICKEL","ONYX","PEBBLE",
         "QUARTZ","ROWAN","SABLE","TUNDRA"]
TARGET_REC = 7

HEAD = ("The following is a long archive of survey records. Read it carefully; "
        "you will be asked about one specific record afterwards.\n\n")
TAIL = (f"\nQuestion: In Record {TARGET_REC}, what is the full survey marker "
        f"(the word and number joined by a hyphen)? Answer with only the "
        f"survey marker, nothing else.\nAnswer:")

def record(i):
    return (f"Record {i}: The archive entry number {i} records the survey marker "
            f"{WORDS[i % 20]}-{1000 + i} and notes that the northern survey party "
            f"passed this point on day {i % 28 + 1} of the expedition, finding "
            f"the ground firm and the weather clear.\n")

def body_text(n_records):
    return HEAD + "".join(record(i) for i in range(n_records))

TARGETS = [  # (manifest name, target tokens, filename)
    ("32k",   32768,  "prompt_032768.txt"),
    ("128k",  131072, "prompt_131072.txt"),
    ("262k",  262144, "prompt_262144.txt"),
    ("500k",  500000, "prompt_500000.txt"),
    ("short", 128,    "prompt_short0128.txt"),
]

def run(*args):
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"FAILED {args}\nstdout={r.stdout}\nstderr={r.stderr}")
    return r.stdout.strip()

def count_file(path):
    out = run(TOK_TOOL, "count", "--model", MODEL, "--file", path)
    return int(out.split()[-1])

def main():
    work = os.path.join(MC9, ".w6_work")
    os.makedirs(work, exist_ok=True)
    tail_path = os.path.join(work, "tail.txt")
    with open(tail_path, "w") as f: f.write(TAIL)
    fixtures = []
    for name, target, fname in TARGETS:
        # Overshoot: ~46 tok/record measured family-wide; use 40 tok/record
        # estimate + margin so the body always exceeds the target.
        n_records = int(target / 40) + 500 if target > 1000 else 20
        body_path = os.path.join(work, f"body_{name}.txt")
        with open(body_path, "w") as f: f.write(body_text(n_records))
        out_path = os.path.join(HERE, fname)
        out = run(TOK_TOOL, "make", "--model", MODEL, "--body", body_path,
                  "--tail", tail_path, "--target", str(target), "--out", out_path)
        print(f"[{name}] make: {out.splitlines()[-1]}")
        counted = count_file(out_path)  # independent re-encode from disk
        assert counted == target, f"{fname}: counted {counted} != target {target}"
        data = open(out_path, "rb").read()
        text = data.decode()
        assert target <= 1000 or "HARROW-1007" in text, f"{fname}: oracle marker HARROW-1007 absent from a large fixture"
        assert text.endswith(TAIL), f"{fname}: oracle tail missing"
        recs = text.count("\nRecord ") + (1 if text.startswith(HEAD) and "Record 0:" in text else 0)
        sha = hashlib.sha256(data).hexdigest()
        print(f"[{name}] VERIFIED count={counted} bytes={len(data)} sha256={sha}")
        fixtures.append({
            "name": name, "file": fname, "path": fname,
            "target_tokens": target, "counted_tokens": counted,
            "bytes": len(data), "sha256": sha,
            "records_approx": recs, "oracle_tail_included": True, "oracle_answer_included": "HARROW-1007" in text,
            "server_verified_tokens": "PENDING",
        })
    manifest = {
        "model": MODEL, "model_bytes": 59402710752,
        "tokenizer": {"source": "GGUF-embedded tokenizer.ggml.*", "vocab": 248320,
                      "merges": 247587, "pre": "qwen4",
                      "counter": "gufo QwenTokenizer::CreateFromGguf (w6_tok_tool, reference_probe --tokenize-only pattern)",
                      "add_bos": False, "add_eos": False},
        "generator": {"script": "gen_fixtures.py",
                      "script_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
                      "derived_from": "/home/volmarr/src/gufo-sr8-soak/gen_prompt.py",
                      "seed_params": {"target_rec": TARGET_REC, "oracle_marker": "HARROW-1007"}},
        "fixtures": fixtures,
    }
    with open(os.path.join(HERE, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(HERE, "manifest.tsv"), "w") as f:
        f.write("name\ttokens\tpath\tsha256\n")
        for fx in fixtures:
            f.write(f"{fx['name']}\t{fx['counted_tokens']}\t{fx['file']}\t{fx['sha256']}\n")
    print("manifest.json + manifest.tsv written")

if __name__ == "__main__":
    main()
