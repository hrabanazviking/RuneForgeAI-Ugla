"""Checker self-check: TOOL VALIDATION ONLY (synthetic fixtures).
Asserts W10's criteria (c) flat and (d) rise against expected.json per
case, prints W11's shed verdicts on the same fixtures (W11-domain;
fixtures carry no rung-transition evidence, so INCONCLUSIVE there is
expected), and separately validates the skeleton rule that an ABSENT
crit_shed_return.py yields NOT_EVALUATED (by running a bare copy of
the W10 files in a temp dir). Exit 0 iff all W10 assertions match."""
import json, os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, "..", "__main__.py")
fail = 0
def run_cli(main_path, case_dir, out_dir):
    r = subprocess.run([sys.executable, main_path, case_dir, "--out-dir", out_dir], capture_output=True, text=True)
    if r.returncode != 0: return None, r
    return json.load(open(os.path.join(out_dir, "verdict.json"))), r
for case in sorted(os.listdir(HERE)):
    cdir = os.path.join(HERE, case); exp_path = os.path.join(cdir, "expected.json")
    if not (case.startswith("case_") and os.path.isfile(exp_path)): continue
    exp = json.load(open(exp_path))
    with tempfile.TemporaryDirectory() as td:
        doc, r = run_cli(MAIN, cdir, td)
    if doc is None:
        print(case, "CLI ERROR", r.returncode, r.stderr.strip()); fail = 1; continue
    got = {c["name"]: c["verdict"] for c in doc["criteria"]}
    ok = doc["overall"] == exp["overall"] and all(got.get(k) == v for k, v in exp.items() if k != "overall")
    print("%s: overall=%s (want %s) flat=%s rise=%s | shed(e)=%s return(f)=%s -> %s" % (
        case, doc["overall"], exp["overall"], got.get("flat_low_end"), got.get("nonlinear_rise_262k"),
        got.get("shed_entry_exit"), got.get("post_trim_return"), "OK" if ok else "MISMATCH"))
    if case == "case_pass":
        rise = [c for c in doc["criteria"] if c["name"] == "nonlinear_rise_262k"][0]
        print("   case_pass rise numbers:", json.dumps(rise["numbers"], default=str))
    if not ok: fail = 1
# skeleton absent-module rule
with tempfile.TemporaryDirectory() as td:
    bare = os.path.join(td, "bare"); os.makedirs(bare)
    for f in ("series.py", "crit_flat_rise.py", "__main__.py"):
        shutil.copy(os.path.join(HERE, "..", f), bare)
    doc, r = run_cli(os.path.join(bare, "__main__.py"), os.path.join(HERE, "case_pass"), os.path.join(td, "out"))
    got = {c["name"]: c["verdict"] for c in doc["criteria"]} if doc else {}
    ne = all(got.get(n) == "NOT_EVALUATED" for n in ("shed_entry_exit", "post_trim_return"))
    print("absent-module skeleton: shed=%s return=%s -> %s" % (got.get("shed_entry_exit"), got.get("post_trim_return"), "OK" if ne else "MISMATCH"))
    if not ne: fail = 1
print("SELFCHECK", "PASS" if not fail else "FAIL")
sys.exit(fail)
