"""MC9 M5 checker CLI (W10 skeleton; W11/W12 plug in here).

Usage:
    python3 -m checker <sweep-run-dir> [--config sweep.env] [--out-dir DIR]
    python3 checker/__main__.py <sweep-run-dir> [--config sweep.env]

Loads every run dir under <sweep-run-dir> (series.load_sweep), runs all
registered criterion modules, and writes verdict.json + verdict.md
(default: into <sweep-run-dir>). Rendering is delegated to W12's
report.py when present (build_verdict/render_md); a basic internal
renderer is the fallback.

Criterion module interface (contract -- see W10_CHECKER_NOTES.md):
  fn(runs, config, timeline) -> {"name", "verdict": PASS|FAIL|INCONCLUSIVE,
                                 "numbers": {...}, "notes": [...]}
  runs: {label: series.RunData}; config: series.Config;
  timeline: {label: {"load"/"steady"/"steady_prime"/"waydown": (a, b)}}

W11's crit_shed_return.py (landed during this slice) exposes a different
native interface -- evaluate(context) with context {run_dir, cfg,
baseline_B}, verdict dicts {criterion, verdict, reason, details, flags},
and CRITERIA = {'e': fn, 'f': fn} taking (run, cfg, B). The adapter in
shed_results() bridges it: it prefers evaluate(), falls back to a
CRITERIA dict/list, and normalizes results to the interface above.
If crit_shed_return.py is ABSENT, its criteria (shed_entry_exit,
post_trim_return) are reported NOT_EVALUATED -- never PASS.

Aggregation (W5 spec sect.10 + skeleton extension): FAIL if any
evaluated criterion FAILs; PASS iff every criterion PASSes; otherwise
INCONCLUSIVE (NOT_EVALUATED blocks PASS, as INCONCLUSIVE does).

Parameters: --config, else <sweep>/sweep.env, else <sweep>/../sweep.env
(W16's file lives at mc9/sweep.env, one level above the run dirs' parent
in staging layout). Unless the config sets PARAMS_RATIFIED=1, output is
labelled UNRATIFIED_PARAMETERS (W5 spec sect.8: the sect.8 table is a
PROPOSAL pending MC8 ratification).
"""
import argparse, importlib, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import series as S
import crit_flat_rise

SHED_NAMES = {"e": "shed_entry_exit", "f": "post_trim_return",
              "shed_entry_exit": "shed_entry_exit", "post_trim_return": "post_trim_return"}

def _norm_shed(v):
    name = str(v.get("name") or v.get("criterion") or "")
    key = name.strip().strip("()").split()[0].lower() if name else ""
    canon = SHED_NAMES.get(key) or ("shed_entry_exit" if "shed" in name else
                                    "post_trim_return" if "trim" in name else name)
    notes = list(v.get("notes") or [])
    if v.get("reason"): notes = [v["reason"]] + notes
    notes += list(v.get("flags") or [])
    return {"name": canon, "verdict": v.get("verdict", "INCONCLUSIVE"),
            "numbers": v.get("numbers") or v.get("details") or {},
            "notes": notes, "reason": v.get("reason"), "flags": v.get("flags") or []}

def shed_results(runs, cfg, timeline, cfg_path):
    """Returns (results, module_present). Bridges W11's interfaces."""
    try:
        mod = importlib.import_module("crit_shed_return")
    except ImportError:
        return ([{"name": n, "verdict": "NOT_EVALUATED", "numbers": {},
                  "notes": ["MODULE_ABSENT: crit_shed_return.py (W11) not present; NOT_EVALUATED, never PASS"]}
                 for n in ("shed_entry_exit", "post_trim_return")], False)
    way = None
    for rd in runs.values():
        if rd.manifest and rd.manifest.get("waydown_run"): way = rd; break
    if way is None: way = runs.get("500k")
    B, _bd = (crit_flat_rise.compute_baseline(runs, cfg, timeline)
              if "32k" in runs else (None, {}))
    if hasattr(mod, "evaluate") and way is not None:
        cfg11 = mod.load_config(way.dir, cfg_path) if hasattr(mod, "load_config") else dict(cfg.values)
        try:
            ctx = {"run_dir": way.dir, "cfg": cfg11, "config": cfg11, "baseline_B": B}
            # W13 glue fix: feed evaluate() a RAW-loaded run. W11's
            # load_run() prefers <run_dir>/timeline.json (W9 tracker
            # output, written in-place by default) -- but that file
            # carries no log lines and no manifest dict, so run-alive
            # (E3) and the trim pattern are unprovable from it and the
            # assembled verdict flips on tracker output placement.
            # The assembled pipeline judges the primary evidence
            # (sampler CSV + engine log), exactly as W11's own
            # CRITERIA-path loader (_run_from_w10) does.
            if hasattr(mod, "_load_raw"):
                try: ctx["run"] = mod._load_raw(way.dir, cfg11)
                except Exception: pass
            out = mod.evaluate(ctx)
            return [_norm_shed(v) for v in out], True
        except Exception as e:
            return ([{"name": n, "verdict": "INCONCLUSIVE", "numbers": {},
                      "notes": ["CRITERION_ERROR: %s: %s" % (type(e).__name__, e)]}
                     for n in ("shed_entry_exit", "post_trim_return")], True)
    crit = getattr(mod, "CRITERIA", None)
    items = []
    if isinstance(crit, dict): items = list(crit.items())
    elif isinstance(crit, (list, tuple)): items = list(crit)
    results = []
    for key, fn in items:
        canon = SHED_NAMES.get(str(key), str(key))
        try:
            v = fn(runs, cfg, timeline)
        except TypeError:
            try:
                run11 = mod.load_run(way.dir, mod.load_config(way.dir, cfg_path)) if (way and hasattr(mod, "load_run")) else way
                v = fn(run11, mod.load_config(way.dir, cfg_path) if hasattr(mod, "load_config") else dict(cfg.values), B)
            except Exception as e:
                v = {"verdict": "INCONCLUSIVE", "reason": "CRITERION_ERROR: %s" % e}
        except Exception as e:
            v = {"verdict": "INCONCLUSIVE", "reason": "CRITERION_ERROR: %s" % e}
        nv = _norm_shed(v if isinstance(v, dict) else {})
        nv["name"] = canon
        results.append(nv)
    if not results:
        results = [{"name": n, "verdict": "INCONCLUSIVE", "numbers": {},
                    "notes": ["SHED_MODULE_INTERFACE_UNRECOGNIZED"]}
                   for n in ("shed_entry_exit", "post_trim_return")]
    return results, True

def aggregate(results):
    # NOT_APPLICABLE criteria (e.g. trim, ruled N/A for M5 v1 by main-chat
    # ruling 2, 2026-12-19) are excluded: they neither pass nor block.
    vs = [r["verdict"] for r in results if r["verdict"] != "NOT_APPLICABLE"]
    if any(v == "FAIL" for v in vs): return "FAIL"
    if vs and all(v == "PASS" for v in vs): return "PASS"
    return "INCONCLUSIVE"

def render_md_basic(doc):
    lines = ["# M5 sweep verdict: %s" % doc["overall"], "",
             "Sweep dir: `%s`" % doc["sweep_dir"], "Config source: `%s`" % doc["config_source"], ""]
    if doc["flags"]: lines += ["Flags: %s" % ", ".join(doc["flags"]), ""]
    lines += ["| Criterion | Verdict |", "|---|---|"]
    for r in doc["criteria"]: lines.append("| %s | %s |" % (r["name"], r["verdict"]))
    lines.append("")
    for r in doc["criteria"]:
        lines += ["## %s -- %s" % (r["name"], r["verdict"]), "", "```json",
                  json.dumps(r["numbers"], indent=2, default=str), "```", ""]
        lines += ["- %s" % n for n in r["notes"]] + [""]
    return "\n".join(lines)

def main(argv=None):
    ap = argparse.ArgumentParser(prog="checker")
    ap.add_argument("sweep_dir")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    if not os.path.isdir(args.sweep_dir):
        print("sweep dir not found: %s" % args.sweep_dir, file=sys.stderr); return 2
    cfg_path = args.config
    if cfg_path is None:
        for cand in (os.path.join(args.sweep_dir, "sweep.env"),
                     os.path.join(os.path.dirname(os.path.abspath(args.sweep_dir)), "sweep.env")):
            if os.path.isfile(cand): cfg_path = cand; break
    cfg = S.Config.from_env_file(cfg_path)
    runs, timeline, notes = S.load_sweep(args.sweep_dir, cfg)
    results = []
    for name, fn in crit_flat_rise.CRITERIA:
        try: r = fn(runs, cfg, timeline)
        except Exception as e:
            r = {"name": name, "verdict": "INCONCLUSIVE", "numbers": {},
                 "notes": ["CRITERION_ERROR: %s: %s" % (type(e).__name__, e)]}
        r.setdefault("name", name); r.setdefault("flags", []); r.setdefault("reason", None)
        results.append(r)
    shed, shed_present = shed_results(runs, cfg, timeline, cfg_path)
    results += shed
    flags = []
    if not cfg.i("PARAMS_RATIFIED"):
        flags += ["UNRATIFIED_PARAMETERS", "THRASH_BINDING_UNRATIFIED"]
    if not shed_present: flags.append("SHED_MODULE_ABSENT")
    for rd in runs.values():
        if rd.primary_all_unavailable: flags.append("PRIMARY_UNAVAILABLE:" + rd.label)
    doc = {"sweep_dir": os.path.abspath(args.sweep_dir), "config_source": cfg.source,
           "parameters": cfg.echo(), "flags": sorted(set(flags)),
           "overall": aggregate(results), "criteria": results,
           "runs": {l: {"dir": rd.dir, "csv": rd.csv_path, "errors": rd.errors,
                        "missing_manifest_fields": rd.missing_fields(),
                        "primary_source": rd.primary_source,
                        "n_rows": 0 if rd.csv is None else len(rd.csv.rows),
                        "n_duplicate_ts": 0 if rd.csv is None else rd.csv.n_duplicate_ts}
                    for l, rd in sorted(runs.items())},
           "load_notes": notes}
    md = None
    try:  # W12 reporter polish, when present
        import report as _rep
        payload = {"criteria": results, "parameters": cfg.echo(), "flags": doc["flags"],
                   "run_manifests": [rd.manifest for rd in runs.values() if rd.manifest],
                   "timelines": {l: {k: list(v) for k, v in tl.items()} for l, tl in timeline.items()},
                   "sweep_id": os.path.basename(os.path.abspath(args.sweep_dir))}
        rep_doc = _rep.build_verdict(payload)
        md = _rep.render_md(rep_doc)
        doc["reporter"] = "report.py (W12)"
        doc["overall"] = rep_doc["overall_verdict"]
        doc["what_would_change"] = rep_doc["what_would_change"]
    except Exception as e:
        doc["reporter"] = "internal fallback (%s: %s)" % (type(e).__name__, e)
    if md is None: md = render_md_basic(doc)
    out_dir = args.out_dir or args.sweep_dir
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "verdict.json"), "w") as f: json.dump(doc, f, indent=2, default=str)
    with open(os.path.join(out_dir, "verdict.md"), "w") as f: f.write(md)
    print(json.dumps({"overall": doc["overall"], "reporter": doc["reporter"],
                      "criteria": {r["name"]: r["verdict"] for r in results},
                      "flags": doc["flags"]}, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
