#!/usr/bin/env python3
"""MC9 verdict reporter (W12) -- renders and aggregates ONLY.

Takes assembled criterion results (+ run manifests + timelines + config
snapshot) produced by the criteria modules / checker (W10 interface:
{name, verdict, numbers, notes}) and renders verdict.json + verdict.md.

This module contains NO threshold logic of its own: it never recomputes
a criterion, a derived quantity (CAP/T/S, baseline, medians, ...), or a
deciding number.  If a number it needs is absent from a criterion
result, it prints ABSENT rather than recomputing it.  The single rule
it does implement is the sweep aggregation rule from the W5 spec
(sect.10, extended by the task brief for NOT_EVALUATED):

  overall PASS         only if every judged criterion PASSes
  overall FAIL         if any criterion FAILs
  overall INCONCLUSIVE otherwise (any INCONCLUSIVE / NOT_EVALUATED,
                       or no criteria at all) -- never PASS

Python 3, standard library only.
"""
import argparse, json, sys
from pathlib import Path

VERDICTS = ("PASS", "FAIL", "INCONCLUSIVE", "NOT_EVALUATED")
ABSENT = "ABSENT"
SCHEMA = "mc9.verdict/1"
AGGREGATION_RULE = ("overall PASS only if every judged criterion PASSes; "
    "any FAIL -> overall FAIL; INCONCLUSIVE/NOT_EVALUATED with no FAIL "
    "-> overall INCONCLUSIVE (never PASS)")

def norm_verdict(v):
    v = str(v).strip().upper() if v is not None else ""
    return v if v in VERDICTS else "NOT_EVALUATED"

def overall_verdict(criteria):
    # Raw verdicts first: NOT_APPLICABLE (trim, main-chat ruling 2
    # 2026-12-19) is excluded from aggregation before norm_verdict would
    # otherwise degrade it to NOT_EVALUATED and block a PASS forever.
    vs = [norm_verdict(c.get("verdict")) for c in criteria
          if str(c.get("verdict")).strip().upper() != "NOT_APPLICABLE"]
    if any(v == "FAIL" for v in vs):
        return "FAIL"
    if vs and all(v == "PASS" for v in vs):
        return "PASS"
    return "INCONCLUSIVE"

def norm_number(entry):
    """Preserve a deciding number and its source verbatim.
    Accepted shapes: scalar, or dict with 'value' plus any of
    run_id/run, file, segment, unit, source (dict or string)."""
    if isinstance(entry, dict) and "value" in entry:
        out = {"value": entry.get("value")}
        src = {}
        if isinstance(entry.get("source"), dict):
            src.update(entry["source"])
        elif entry.get("source") is not None:
            src["description"] = entry["source"]
        for k in ("run_id", "run", "file", "segment"):
            if entry.get(k) is not None:
                src.setdefault(k, entry[k])
        out["source"] = src if src else None
        if entry.get("unit") is not None:
            out["unit"] = entry["unit"]
        for k, v in entry.items():
            if k not in ("value", "source", "run_id", "run", "file", "segment", "unit"):
                out[k] = v
        return out
    if isinstance(entry, dict):
        return {"value": entry, "source": None}
    return {"value": entry, "source": None}

def norm_criterion(c):
    numbers = c.get("numbers")
    has_numbers = isinstance(numbers, dict) and bool(numbers)
    notes = c.get("notes", [])
    if isinstance(notes, str):
        notes = [notes] if notes else []
    flags = c.get("flags", [])
    if isinstance(flags, str):
        flags = [flags]
    out = {
        "name": str(c.get("name", ABSENT)),
        "verdict": norm_verdict(c.get("verdict")),
        "numbers": {k: norm_number(v) for k, v in numbers.items()} if has_numbers else {},
        "numbers_status": "present" if has_numbers else ABSENT,
        "notes": list(notes),
        "flags": list(flags),
    }
    for k in ("reason", "reasons", "dependencies", "depends_on"):
        if c.get(k) is not None:
            out[k] = c[k]
    if str(c.get("verdict", "")).strip().upper() not in VERDICTS and c.get("verdict") is not None:
        out["verdict_as_supplied"] = c["verdict"]
    return out

def collect_strings(obj, acc):
    if isinstance(obj, str):
        acc.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            collect_strings(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            collect_strings(v, acc)
    return acc

def what_would_change(criteria, config, manifests, timelines, flags):
    """Data-driven only: every line is derived from a verdict, note,
    flag, or missing input actually present in the supplied results.
    No thresholds are consulted or introduced here."""
    lines = []
    for c in criteria:
        if c["verdict"] == "PASS":
            continue
        why = "; ".join(str(x) for x in (c.get("notes") or []))
        reason = c.get("reason") or ("; ".join(map(str, c["reasons"])) if c.get("reasons") else "")
        detail = reason or why or "no reason recorded in the criterion result"
        lines.append(f"Criterion {c['name']} is {c['verdict']} ({detail}) -- "
                     "the overall verdict cannot become PASS until this criterion "
                     "is judged PASS on supplied evidence.")
        if c["numbers_status"] == ABSENT:
            lines.append(f"Criterion {c['name']}: deciding numbers are ABSENT in the "
                         "supplied result; supplying them (with run id, file and "
                         "segment sources) could change this verdict.")
    texts = collect_strings([criteria, manifests or [], timelines or [], flags], [])
    joined = "\n".join(texts)
    seen = set()
    def add(line):
        if line not in seen:
            seen.add(line); lines.append(line)
    if "unavailable" in joined.lower():
        add("One or more counters/inputs were reported 'unavailable' in the supplied "
            "results; if those counters become available and the affected criteria "
            "are re-judged, this verdict could change.")
    if "CROSSCHECK_MISSING" in joined:
        add("Flag CROSSCHECK_MISSING is present: a missing cross-check counter was "
            "reported; supplying it could change confidence in the affected verdict(s).")
    if "UNRATIFIED" in joined:
        add("Unratified-parameter / unratified-binding flags are present (see flags); "
            "MC8 ratification (W5 spec sect.9) could change how the criteria are judged.")
    if "trim" in joined.lower() or "MC6" in joined:
        add("Trim / log-source material is referenced as missing or pending: the "
            "trim log pattern and related log sources are MC6-owned (W5 spec sect.9); "
            "until they are supplied/ratified, criteria depending on them cannot "
            "rise above INCONCLUSIVE.")
    if "yarn_serve" in joined:
        state = "unverified" if "unverified" in joined else "as recorded in the supplied results"
        add(f"yarn_serve={state}: this flag from the supplied run material (e.g. the "
            "500k run) is carried verbatim; verifying yarn_serve could change the "
            "affected criterion verdict(s).")
    if config is None:
        add("Config snapshot is ABSENT: supplying CAP, T, S and every parameter value "
            "used would be required for a fully sourced report (values are not "
            "recomputed here).")
    if not manifests:
        add("Run manifests are ABSENT: supplying the per-run manifests would be "
            "required to source the deciding numbers to specific runs.")
    if not lines:
        lines.append("Nothing in the supplied results indicates a pending change: "
                     "all judged criteria PASSed on the numbers supplied. A different "
                     "verdict would require different criterion results, not a "
                     "recomputation by this reporter.")
    return lines

def build_verdict(payload):
    if isinstance(payload, list):
        raw_criteria, rest = payload, {}
    elif isinstance(payload, dict):
        raw_criteria = payload.get("criteria") or payload.get("criterion_results") or []
        rest = payload
    else:
        raw_criteria, rest = [], {}
    criteria = [norm_criterion(c) for c in raw_criteria]
    config = rest.get("config_snapshot") or rest.get("config") or rest.get("parameters")
    manifests = rest.get("run_manifests") or rest.get("manifests") or []
    timelines = rest.get("timelines") or []
    flags = []
    for c in criteria:
        flags.extend(c["flags"])
    for f in (rest.get("flags") or []):
        if f not in flags:
            flags.append(f)
    texts = collect_strings([raw_criteria, rest], [])
    if any("yarn_serve" in t and "unverified" in t for t in texts) and "yarn_serve=unverified" not in flags:
        flags.append("yarn_serve=unverified")
    changes = what_would_change(criteria, config, manifests, timelines, flags)
    return {
        "schema": SCHEMA,
        "generated_by": "checker/report.py (W12, MC9) -- renders and aggregates only; no threshold logic",
        "sweep_id": rest.get("sweep_id"), "label": rest.get("label"),
        "overall_verdict": overall_verdict(criteria),
        "aggregation_rule": AGGREGATION_RULE,
        "criteria": criteria,
        "config_snapshot": config if config is not None else ABSENT,
        "run_manifests": manifests if manifests else ABSENT,
        "timelines": timelines if timelines else ABSENT,
        "flags": flags,
        "what_would_change": changes,
    }

def fmt_number(name, n):
    v = n.get("value")
    s = f"{name}={v}"
    if n.get("unit"):
        s += f" {n['unit']}"
    src = n.get("source")
    if src:
        parts = [f"{k}={src[k]}" for k in ("run_id", "run", "file", "segment") if src.get(k) is not None]
        parts += [f"{k}={v2}" for k, v2 in src.items() if k not in ("run_id", "run", "file", "segment")]
        if parts:
            s += " (source: " + ", ".join(parts) + ")"
    return s

def render_md(v):
    out = []
    _flags = v.get("flags") or []
    _qual = " (UNRATIFIED_PARAMETERS)" if any("UNRATIFIED" in str(x) for x in _flags) else ""
    out.append(f"# Overall verdict: {v['overall_verdict']}{_qual}")
    out.append("")
    if v.get("label"):
        out.append(f"Label: {v['label']}")
        out.append("")
    if v.get("sweep_id"):
        out.append(f"Sweep: {v['sweep_id']}")
        out.append("")
    out.append(f"Aggregation rule: {v['aggregation_rule']}.")
    out.append("")
    out.append("## Criterion verdicts")
    out.append("")
    out.append("| Criterion | Verdict | Deciding numbers |")
    out.append("|---|---|---|")
    for c in v["criteria"]:
        if c["numbers"]:
            nums = "; ".join(fmt_number(k, n) for k, n in c["numbers"].items())
        else:
            nums = ABSENT
        out.append(f"| {c['name']} | {c['verdict']} | {nums.replace('|', '/')} |")
    if not v["criteria"]:
        out.append(f"| {ABSENT} | NOT_EVALUATED | {ABSENT} |")
    out.append("")
    out.append("## Config snapshot")
    out.append("")
    if isinstance(v["config_snapshot"], dict):
        for k, val in v["config_snapshot"].items():
            out.append(f"- {k}: {val}")
    else:
        out.append(ABSENT)
    out.append("")
    out.append("## Evidence")
    out.append("")
    for c in v["criteria"]:
        out.append(f"### {c['name']} -- {c['verdict']}")
        out.append("")
        if c["numbers"]:
            out.append("Deciding numbers: " + "; ".join(fmt_number(k, n) for k, n in c["numbers"].items()) + ".")
        else:
            out.append(f"Deciding numbers: {ABSENT} (none supplied in the criterion result; none recomputed here).")
        for note in c["notes"]:
            out.append(f"Note: {note}")
        if c.get("reason"):
            out.append(f"Reason: {c['reason']}")
        if c["flags"]:
            out.append("Flags: " + ", ".join(map(str, c["flags"])) + ".")
        out.append("")
    if v["flags"]:
        out.append("Sweep flags: " + ", ".join(map(str, v["flags"])) + ".")
        out.append("")
    out.append("## What would change this verdict")
    out.append("")
    for line in v["what_would_change"]:
        out.append(f"- {line}")
    out.append("")
    return "\n".join(out)

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def main(argv=None):
    ap = argparse.ArgumentParser(description="MC9 verdict reporter (aggregation/rendering only)")
    ap.add_argument("input", help="JSON file: list of criterion results, or object with criteria/config_snapshot/run_manifests/timelines")
    ap.add_argument("--manifests", help="optional JSON file with run manifests (overrides embedded)")
    ap.add_argument("--timelines", help="optional JSON file with timelines (overrides embedded)")
    ap.add_argument("--config", help="optional JSON file with config snapshot (overrides embedded)")
    ap.add_argument("--out-dir", help="directory for verdict.json/verdict.md (default: cwd)")
    ap.add_argument("--verdict-json"); ap.add_argument("--verdict-md")
    a = ap.parse_args(argv)
    payload = load_json(a.input)
    if not isinstance(payload, dict):
        payload = {"criteria": payload}
    if a.manifests:
        payload["run_manifests"] = load_json(a.manifests)
    if a.timelines:
        payload["timelines"] = load_json(a.timelines)
    if a.config:
        payload["config_snapshot"] = load_json(a.config)
    v = build_verdict(payload)
    outdir = Path(a.out_dir) if a.out_dir else Path.cwd()
    outdir.mkdir(parents=True, exist_ok=True)
    pj = Path(a.verdict_json) if a.verdict_json else outdir / "verdict.json"
    pm = Path(a.verdict_md) if a.verdict_md else outdir / "verdict.md"
    pj.write_text(json.dumps(v, indent=2) + "\n", encoding="utf-8")
    pm.write_text(render_md(v), encoding="utf-8")
    print(f"overall={v['overall_verdict']} wrote {pj} and {pm}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
