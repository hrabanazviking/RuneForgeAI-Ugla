#!/usr/bin/env python3
"""W13 E2E verifier: compares pipeline outputs (tracker timelines +
checker verdict.json/verdict.md) against expected_verdicts.json.
TOOL VALIDATION ONLY -- synthetic fixtures, not ladder evidence."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
exp = json.load(open(os.path.join(HERE, "expected_verdicts.json")))
fails = []
for case, e in exp.items():
    if case.startswith("_"): continue
    vp = os.path.join(HERE, "output", case, "verdict.json")
    mp = os.path.join(HERE, "output", case, "verdict.md")
    if not (os.path.isfile(vp) and os.path.isfile(mp)):
        fails.append(f"{case}: verdict.json/verdict.md missing"); continue
    d = json.load(open(vp))
    md = open(mp).read()
    got = {r["name"]: r["verdict"] for r in d["criteria"]}
    if d["overall"] != e["overall"]: fails.append(f"{case}: overall {d['overall']} != {e['overall']}")
    if got != e["criteria"]: fails.append(f"{case}: criteria {got} != {e['criteria']}")
    for name, reason in e.get("reasons", {}).items():
        r = [x for x in d["criteria"] if x["name"] == name][0]
        if r.get("reason") != reason: fails.append(f"{case}: {name} reason {r.get('reason')} != {reason}")
    if f"# Overall verdict: {e['overall']}" not in md: fails.append(f"{case}: verdict.md headline mismatch")
    if d.get("reporter") != "report.py (W12)": fails.append(f"{case}: reporter is {d.get('reporter')!r}, expected report.py (W12)")
    for key, cls in e.get("tracker_500k_events", {}).items():
        a, b = key.split("->")
        tl = json.load(open(os.path.join(HERE, "timelines", case, "500k", "timeline.json")))
        m = [ev for ev in tl["events"] if ev["from"] == a and ev["to"] == b]
        if not m or m[0]["classification"] != cls: fails.append(f"{case}: tracker {key} != {cls} (got {m[0]['classification'] if m else None})")
    print(f"{case}: overall={d['overall']} criteria={got}")
if fails:
    print("E2E VERIFY FAIL:"); [print(" -", f) for f in fails]; sys.exit(1)
print("E2E VERIFY PASS (synthetic tool validation only -- not ladder evidence)")
