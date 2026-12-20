"""MC9 M5 checker -- criteria (b) baseline, (c) flat, (d) rise (W10).

Implements W5 spec sections 4.2, 4.3 and 5.1/5.2 on the smoothed
restore-rate series R built by series.py. Criterion (e)/(f) live in
W11's crit_shed_return.py, NOT here.

Criterion function interface (shared with W11/W12 -- see
W10_CHECKER_NOTES.md):
    fn(runs, config, timeline) -> {
        "name": str,
        "verdict": "PASS" | "FAIL" | "INCONCLUSIVE",
        "numbers": {str: number|None|dict},
        "notes": [str, ...],          # reasons / flags, machine-greppable
    }
runs: {label: series.RunData}; config: series.Config;
timeline: {label: {"steady_prime": (a, b), "steady": (a, b), ...}}
"""
import series as S

LOW_RUNS = ("32k", "128k")

def _seg(run, timeline, cfg):
    tl = timeline.get(run.label)
    if tl is None or "steady_prime" not in tl: return None
    return tl["steady_prime"]

def _run_precheck(run, timeline, cfg):
    """Returns (seg, stats, defined_points, inconclusive_reason|None)."""
    seg = _seg(run, timeline, cfg)
    if seg is None: return None, None, [], "MISSING_INPUT"
    a, b = seg
    if b - a < cfg.f("MIN_STEADY_S"):
        return seg, None, [], "SEGMENT_TOO_SHORT"
    stats = S.segment_stats(run.primary_raw, a, b, cfg)
    pts = S.defined_in(run.R, a, b)
    if run.primary_all_unavailable or run.primary_source is None:
        return seg, stats, pts, "PRIMARY_UNAVAILABLE"
    if not stats["judgeable"]:
        return seg, stats, pts, "COVERAGE"
    if len(pts) < cfg.f("MIN_STEADY_S"):
        return seg, stats, pts, "SEGMENT_TOO_SHORT"
    return seg, stats, pts, None

def _flat_test(run, B, timeline, cfg):
    """Spec 4.3 three-part flat test for one run against baseline B.
    Returns (is_flat|None, numbers, notes); is_flat None => unjudgeable."""
    seg, stats, pts, reason = _run_precheck(run, timeline, cfg)
    nums = {"segment": seg, "coverage": None if stats is None else stats["coverage"],
            "max_hole_s": None if stats is None else stats["max_hole_s"],
            "n_defined": len(pts)}
    notes = []
    if reason: return None, nums, [reason]
    a, b = seg
    xc = S.crosscheck_segment(run.csv, run.R, a, b, cfg)
    nums["xcheck_P"] = xc["P"]; nums["xcheck_X"] = xc["X"]
    if xc["flag"]: notes.append(xc["flag"])
    if xc["flag"] == "CROSSCHECK_DIVERGENT":
        return None, nums, notes + ["CROSSCHECK_DIVERGENT"]
    vals = [v for _, v in pts]
    med, p = S.median(vals), S.p95(vals)
    beta = S.ols_slope(pts)
    level_cap = max(B * cfg.f("FLAT_LEVEL_MULT"), B + cfg.f("FLAT_LEVEL_ABS"))
    drift_cap = max(B * cfg.f("FLAT_DRIFT_FRAC"), cfg.f("FLAT_LEVEL_ABS"))
    storm_run = S.max_consecutive_at_least(pts, cfg.f("THRASH_PER_S"))
    storm = storm_run >= cfg.i("THRASH_SUSTAIN_S")
    level_ok = p is not None and p <= level_cap
    slope_ok = (beta is not None and beta <= cfg.f("FLAT_SLOPE_PER_S")
                and beta * (b - a) <= drift_cap)
    nums.update({"median": med, "p95": p, "slope_per_s": beta,
                 "level_cap": level_cap, "drift_cap": drift_cap,
                 "level_ok": level_ok, "slope_ok": slope_ok,
                 "hidden_storm": storm, "storm_run_samples": storm_run})
    if not level_ok: notes.append("LEVEL_EXCEEDED")
    if not slope_ok: notes.append("SLOPE_EXCEEDED")
    if storm: notes.append("HIDDEN_STORM")
    return (level_ok and slope_ok and not storm), nums, notes

def compute_baseline(runs, config, timeline):
    """Spec 4.2: B := med(STEADY') of the 32k run, only if 32k is
    judgeable AND passes its own flat test. Returns (B|None, detail)."""
    cfg = config
    run = runs.get("32k")
    if run is None: return None, {"reason": "MISSING_INPUT"}
    seg, stats, pts, reason = _run_precheck(run, timeline, cfg)
    if reason: return None, {"reason": reason}
    a, b = seg
    B = S.median([v for _, v in pts])
    detail = {"B": B, "B_raw": S.median([v for ts, v in run.primary_raw if a <= ts <= b and v is not None]),
              "n_defined": len(pts), "coverage": stats["coverage"]}
    flat, fnums, fnotes = _flat_test(run, B, timeline, cfg)
    detail["flat32"] = fnums; detail["flat32_notes"] = fnotes
    if flat is None: return None, dict(detail, reason=fnotes[0] if fnotes else "INCONCLUSIVE")
    if not flat: return None, dict(detail, reason="BASELINE_UNDEFINED_32K_NOT_FLAT")
    return B, detail

def criterion_flat(runs, config, timeline):
    cfg = config; nums, notes = {}, []
    missing = [l for l in LOW_RUNS if l not in runs]
    if missing:
        return {"name": "flat_low_end", "verdict": "INCONCLUSIVE",
                "numbers": {}, "notes": ["MISSING_INPUT"] + missing}
    B, bdetail = compute_baseline(runs, cfg, timeline)
    nums["baseline"] = bdetail
    results = {}
    for label in LOW_RUNS:
        run = runs[label]
        if label == "32k" and B is not None:
            results[label] = (True, bdetail.get("flat32", {}), bdetail.get("flat32_notes", []))
        elif label == "32k":
            # 32k unjudgeable or not flat: distinguish the two.
            if bdetail.get("reason") == "BASELINE_UNDEFINED_32K_NOT_FLAT":
                results[label] = (False, bdetail.get("flat32", {}), bdetail.get("flat32_notes", []))
            else:
                results[label] = (None, bdetail.get("flat32", {}), [bdetail.get("reason", "INCONCLUSIVE")])
        else:
            # 128k is tested against B; if B undefined because 32k was
            # unjudgeable, 128k cannot be judged against a baseline --
            # but its within-run shape is still reported via B=its own
            # median fallback ONLY in numbers, never as a verdict input.
            if B is None and bdetail.get("reason") != "BASELINE_UNDEFINED_32K_NOT_FLAT":
                results[label] = (None, {}, [bdetail.get("reason", "BASELINE_UNDEFINED")])
            else:
                Beff = B if B is not None else S.median([v for _, v in S.defined_in(runs["32k"].R, *_seg(runs["32k"], timeline, cfg))]) if _seg(runs["32k"], timeline, cfg) else None
                if Beff is None:
                    results[label] = (None, {}, ["BASELINE_UNDEFINED"])
                else:
                    results[label] = _flat_test(run, Beff, timeline, cfg)
    nums["per_run"] = {l: r[1] for l, r in results.items()}
    for l, r in results.items(): notes += ["%s:%s" % (l, n) for n in r[2]]
    vals = [r[0] for r in results.values()]
    if any(v is None for v in vals): verdict = "INCONCLUSIVE"
    elif all(vals): verdict = "PASS"
    else: verdict = "FAIL"
    if B is not None: nums["B"] = B
    return {"name": "flat_low_end", "verdict": verdict, "numbers": nums, "notes": notes}

def criterion_rise(runs, config, timeline):
    cfg = config; nums, notes = {}, []
    need = ("32k", "128k", "262k")
    if any(l not in runs for l in need):
        return {"name": "nonlinear_rise_262k", "verdict": "INCONCLUSIVE",
                "numbers": {}, "notes": ["MISSING_INPUT"]}
    flat = criterion_flat(runs, cfg, timeline)
    nums["flat_verdict"] = flat["verdict"]
    # Judgeability of the three segments first (spec 5.1 preamble).
    L, xs = {}, {}
    for label in need + (("500k",) if "500k" in runs else ()):
        run = runs[label]
        seg, stats, pts, reason = _run_precheck(run, timeline, cfg)
        if reason and label in need:
            return {"name": "nonlinear_rise_262k", "verdict": "INCONCLUSIVE",
                    "numbers": nums, "notes": [reason, "run:" + label]}
        if reason: continue
        xc = S.crosscheck_segment(run.csv, run.R, seg[0], seg[1], cfg)
        if xc["flag"] == "CROSSCHECK_DIVERGENT" and label in need:
            return {"name": "nonlinear_rise_262k", "verdict": "INCONCLUSIVE",
                    "numbers": nums, "notes": ["CROSSCHECK_DIVERGENT", "run:" + label]}
        if xc["flag"]: notes.append(label + ":" + xc["flag"])
        L[label] = S.median([v for _, v in pts])
        xs[label] = float(run.manifest["context_tokens"])
    L32, L128, L262 = L["32k"], L["128k"], L["262k"]
    x32, x128, x262 = xs["32k"], xs["128k"], xs["262k"]
    Lpred = L128 + (L128 - L32) * (x262 - x128) / (x128 - x32)
    thresh = cfg.f("RISE_FACTOR") * max(Lpred, cfg.f("RISE_FLOOR_ABS"))
    seg262 = _seg(runs["262k"], timeline, cfg)
    pts262 = S.defined_in(runs["262k"].R, seg262[0], seg262[1])
    sustained = S.max_consecutive_at_least(pts262, thresh)
    exceed_ok = (L262 >= thresh) and (L262 - Lpred >= cfg.f("RISE_ABS"))
    sustain_ok = sustained >= cfg.i("RISE_SUSTAIN_S")
    nums.update({"L32": L32, "L128": L128, "L262": L262, "L_pred_262": Lpred,
                 "rise_threshold": thresh, "exceed_ok": exceed_ok,
                 "sustained_samples_at_threshold": sustained, "sustain_ok": sustain_ok,
                 "x_tokens": xs})
    if "500k" in L:  # spec 5.2: reported, never judged
        Lpred500 = L128 + (L128 - L32) * (xs["500k"] - x128) / (x128 - x32)
        nums["L500_reported_not_judged"] = L["500k"]
        nums["L_pred_500_reported_not_judged"] = Lpred500
    if flat["verdict"] == "INCONCLUSIVE":
        return {"name": "nonlinear_rise_262k", "verdict": "INCONCLUSIVE",
                "numbers": nums, "notes": notes + ["FLAT_INCONCLUSIVE"]}
    if flat["verdict"] != "PASS":
        notes.append("DEPENDENCE_FLAT_NOT_PASS")
        return {"name": "nonlinear_rise_262k", "verdict": "FAIL",
                "numbers": nums, "notes": notes}
    if not exceed_ok: notes.append("EXCEEDANCE_NOT_MET")
    if not sustain_ok: notes.append("NOT_SUSTAINED")
    verdict = "PASS" if (exceed_ok and sustain_ok) else "FAIL"
    return {"name": "nonlinear_rise_262k", "verdict": verdict,
            "numbers": nums, "notes": notes}

CRITERIA = [("flat_low_end", criterion_flat), ("nonlinear_rise_262k", criterion_rise)]
