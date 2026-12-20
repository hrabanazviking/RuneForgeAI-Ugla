#!/usr/bin/env python3
"""MC9 W11 -- criteria checker part 2: SHED entry/exit (spec s6 / (e)) and
post-trim return to baseline (spec s7 / (f)).

Implements W5_METRIC_AND_CRITERIA_SPEC.md s6 and s7 (PROPOSAL, staged for
MC8 ratification; verdicts produced with unratified parameters are flagged
UNRATIFIED_PARAMETERS by the caller/registry layer, see W11 notes).

Interface (per W10 module-interface expectation; W10 files were not yet on
disk at build time -- see W11_SHED_RETURN_NOTES.md):
  - load_config(run_dir=None, config_path=None) -> dict
  - load_run(run_dir, cfg) -> RunData   (timeline.json if present, else raw
    sampler CSV + engine log + manifest)
  - check_shed_entry_exit(run, cfg) -> verdict dict        [criterion (e)]
  - check_post_trim_return(run, cfg, baseline_B, shed=None) -> verdict dict
                                                             [criterion (f)]
  - evaluate(context) -> list of verdict dicts  (adapter: context keys
    run_dir | run, config | cfg, baseline_B)
  - CRITERIA registry: {'e': fn, 'f': fn} taking (run, cfg, baseline_B)

Verdict dict: {criterion, verdict: PASS|FAIL|INCONCLUSIVE, reason,
details, flags}.  Stdlib only.  All thresholds/parameters come from the
config dict (sweep.env over DEFAULT_CONFIG); no bare literals in logic.
Usage fractions are against T from the run manifest cap:
  R = max(0.12*C, 6 GiB), T = C - R   (Vince s2.1).
"""
import csv, json, math, os, re
from datetime import datetime

GIB = 2 ** 30
RUNGS = ("NORMAL", "WATCH", "SHED_1", "SHED_2")
_SPELL = {"kNormal": "NORMAL", "kWatch": "WATCH", "kShed1": "SHED_1", "kShed2": "SHED_2"}
def _norm_rung(r): return _SPELL.get(r, r)
RUNG_ORDER = {r: i for i, r in enumerate(RUNGS)}

DEFAULT_CONFIG = {
    # spec s8 proposed defaults (MC8 ratification pending)
    "SMOOTH_W_S": 5.0, "SMOOTH_MIN_VALID": 4,
    "COVERAGE_MIN": 0.95, "GAP_MAX_S": 3.0,
    "THRASH_PER_S": 50.0, "THRASH_SUSTAIN_S": 5.0,
    "JOIN_TOL_S": 2.0, "EXIT_CONFIRM_SAMPLES": 3,
    "MIN_DWELL_S": 10.0, "POST_EXIT_CONTINUATION_S": 30.0,
    "TRIM_SETTLE_S": 30.0, "POST_TRIM_WINDOW_S": 60.0,
    "BASE_TOL_MULT": 1.5, "BASE_TOL_ABS": 5.0,
    "RETURN_SUSTAIN_FRAC": 0.95,
    # fixed ladder values (Vince s2.1/s2.2) -- config-carried, not literals
    "SHED_1_ENTER_FRAC": 0.92, "SHED_2_ENTER_FRAC": 0.95,
    "SHED_1_EXIT_FRAC": 0.82, "SHED_2_EXIT_FRAC": 0.85,
    "EVICT_FAULT_COUNT": 3, "EVICT_FAULT_WINDOW_S": 10.0,
    "RESERVE_FRAC": 0.12, "RESERVE_MIN_GIB": 6.0,
    "USAGE_GAP_MAX_S": 5.0,
    # log-evidence patterns (pre-run manifest material per spec s6.1;
    # overridable via sweep.env / manifest)
    "SHUTDOWN_PATTERNS": "event=shutdown_requested,event=terminated,event=shutdown,crash",
    "PROGRESS_FIELDS": "generated_tokens=,prompt_tokens=,token_count=,tokens_generated=",
    "PRIMARY_COLUMN": "kfd_svm_range_restore_work_per_s",
    "CUMULATIVE_COLUMN": "kfd_svm_range_restore_work",
    "USAGE_COLUMN": "mem_info_gtt_used",
}

def _coerce(v):
    try:
        f = float(v)
        return int(f) if f == int(f) and "." not in str(v) else f
    except (TypeError, ValueError):
        return v

def load_config(run_dir=None, config_path=None):
    """DEFAULT_CONFIG overlaid with sweep.env (config_path, else
    $MC9_SWEEP_ENV, else <run_dir>/sweep.env, else ../sweep.env)."""
    cfg = dict(DEFAULT_CONFIG)
    paths = []
    if config_path: paths.append(config_path)
    if os.environ.get("MC9_SWEEP_ENV"): paths.append(os.environ["MC9_SWEEP_ENV"])
    if run_dir:
        paths += [os.path.join(run_dir, "sweep.env"),
                  os.path.join(os.path.dirname(os.path.abspath(run_dir)), "sweep.env")]
    for p in paths:
        if p and os.path.isfile(p):
            for line in open(p, encoding="utf-8"):
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line: continue
                k, v = line.split("=", 1)
                cfg[k.strip()] = _coerce(v.strip())
            cfg["_config_source"] = p
            break
    return cfg

def _num(x):
    """Valid sample value per spec s3.1 rule 2, else None."""
    if x is None: return None
    if isinstance(x, (int, float)):
        return float(x) if math.isfinite(x) and x >= 0 else None
    s = str(x).strip()
    if not s or s == "unavailable": return None
    try: f = float(s)
    except ValueError: return None
    return f if math.isfinite(f) and f >= 0 else None

def _median(vals):
    if not vals: return None
    s = sorted(vals); n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

def verdict(criterion, v, reason, details=None, flags=None):
    return {"criterion": criterion, "verdict": v, "reason": reason,
            "details": details or {}, "flags": flags or []}

# ---------------------------------------------------------------- loading
class RunData:
    def __init__(self):
        self.manifest = {}
        self.samples = []        # {ts, gtt (bytes|None), r_raw, r (smoothed)}
        self.transitions = []    # {ts, from, to, raw}
        self.log_lines = []      # {ts, text}  every timestamped log line
        self.sampler_start = None; self.sampler_stop = None
        self.source = None
    @property
    def last_sample_ts(self):
        return self.samples[-1]["ts"] if self.samples else None
    @property
    def sampler_end(self):
        return self.sampler_stop if self.sampler_stop is not None else self.last_sample_ts

_TS_EPOCH_RE = re.compile(r"ts_epoch=([0-9]+(?:\.[0-9]+)?)|epoch=([0-9]+(?:\.[0-9]+)?)")
_TS_LEAD_RE = re.compile(r"^(\d{10,}(?:\.\d+)?)\b")
_TS_W3_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})")
_TS_ISO_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:?\d{2}|Z)?)")
_RUNG_RE = re.compile(r"event=pressure_rung\s+from=(NORMAL|WATCH|SHED_1|SHED_2|kNormal|kWatch|kShed1|kShed2)\s+to=(NORMAL|WATCH|SHED_1|SHED_2|kNormal|kWatch|kShed1|kShed2)")

def parse_log_ts(line):
    """Epoch seconds for a log line, or None. Precedence: explicit
    ts_epoch=/epoch= token; leading epoch; ISO-8601 with offset; W3
    'YYYY-MM-DD HH:MM:SS' local time (mktime -- same-box clock, W3 s3)."""
    m = _TS_EPOCH_RE.search(line)
    if m: return float(m.group(1) or m.group(2))
    m = _TS_LEAD_RE.match(line)
    if m: return float(m.group(1))
    m = _TS_ISO_RE.search(line)
    if m:
        try: return datetime.fromisoformat(m.group(1).replace("Z", "+00:00")).timestamp()
        except ValueError: pass
    m = _TS_W3_RE.match(line)
    if m:
        import time as _t
        try: return _t.mktime(datetime.strptime(m.group(1) + " " + m.group(2), "%Y-%m-%d %H:%M:%S").timetuple())
        except ValueError: return None
    return None

def _smooth(samples, cfg):
    """Spec s3.2 trailing-window mean; undefined below SMOOTH_MIN_VALID."""
    w, minv = float(cfg["SMOOTH_W_S"]), int(cfg["SMOOTH_MIN_VALID"])
    for i, s in enumerate(samples):
        vals = [o["r_raw"] for o in samples[:i + 1]
                if o["r_raw"] is not None and s["ts"] - w < o["ts"] <= s["ts"]]
        s["r"] = (sum(vals) / len(vals)) if len(vals) >= minv else None

def _finish(run, cfg):
    run.samples = [s for s in sorted(run.samples, key=lambda s: s["ts"])]
    # drop non-increasing ts (spec s3.1 rule 1)
    kept, prev = [], None
    for s in run.samples:
        if prev is not None and s["ts"] <= prev: continue
        kept.append(s); prev = s["ts"]
    run.samples = kept
    _smooth(run.samples, cfg)
    run.transitions.sort(key=lambda t: t["ts"])
    run.log_lines.sort(key=lambda l: l["ts"])
    return run

def _load_timeline(path, cfg):
    d = json.load(open(path, encoding="utf-8"))
    run = RunData(); run.source = "timeline.json"
    _man = d.get("manifest")
    run.manifest = _man if isinstance(_man, dict) else {}
    if "cap_C_bytes" in d and "cap_C_bytes" not in run.manifest: run.manifest["cap_C_bytes"] = d["cap_C_bytes"]
    for row in d.get("samples", d.get("sampler_rows", d.get("rows", d.get("timeline", [])))):
        ts = _num(row.get("ts"))
        if ts is None: continue
        run.samples.append({"ts": float(row["ts"]),
            "gtt": _num(row.get(cfg["USAGE_COLUMN"], row.get("gtt_used", row.get("gtt")))),
            "r_raw": _num(row.get(cfg["PRIMARY_COLUMN"], row.get("restore_rate_per_s", row.get("r_raw"))))})
    for t in d.get("transitions", []):
        ts = _num(t.get("ts"))
        if ts is not None and t.get("to") in RUNGS:
            run.transitions.append({"ts": float(t["ts"]), "from": t.get("from"), "to": t["to"], "raw": t.get("raw", "")})
    for l in d.get("log_lines", d.get("log", [])):
        if isinstance(l, dict) and _num(l.get("ts")) is not None:
            run.log_lines.append({"ts": float(l["ts"]), "text": l.get("text", "")})
        elif isinstance(l, str):
            ts = parse_log_ts(l)
            if ts is not None: run.log_lines.append({"ts": ts, "text": l})
    run.sampler_start = _num(d.get("sampler_start_ts"))
    run.sampler_stop = _num(d.get("sampler_stop_ts"))
    return _finish(run, cfg)

def _load_raw(run_dir, cfg):
    run = RunData(); run.source = "raw csv/log"
    man = {}
    for name in os.listdir(run_dir):
        if name.startswith("manifest") and name.endswith((".json",)):
            man = json.load(open(os.path.join(run_dir, name), encoding="utf-8"))
    run.manifest = man
    csv_path = man.get("sampler_csv")
    if not csv_path or not os.path.isabs(csv_path):
        cand = [n for n in sorted(os.listdir(run_dir)) if n.endswith(".csv")]
        csv_path = os.path.join(run_dir, cand[0]) if cand else None
    if csv_path and os.path.isfile(csv_path):
        rows = []
        for line in open(csv_path, encoding="utf-8"):
            if line.startswith("#"):
                if "evict-sampler start" in line: pass
                continue
            rows.append(line)
        prev_cum = None
        for row in csv.DictReader(rows):
            ts = _num(row.get("ts"))
            if ts is None:
                try:
                    from datetime import datetime as _dt
                    ts = _dt.fromisoformat(str(row.get("ts")).strip()).timestamp()
                except (ValueError, AttributeError):
                    ts = None
            if ts is None: continue
            r_raw = _num(row.get(cfg["PRIMARY_COLUMN"]))
            if r_raw is None and cfg["CUMULATIVE_COLUMN"] in row:
                cum = _num(row.get(cfg["CUMULATIVE_COLUMN"]))
                if cum is not None and prev_cum is not None and run.samples:
                    dt = ts - run.samples[-1]["ts"]
                    if dt > 0 and cum >= prev_cum[1]:
                        r_raw = (cum - prev_cum[1]) / dt
                if cum is not None: prev_cum = (ts, cum)
            run.samples.append({"ts": float(row["ts"]), "gtt": _num(row.get(cfg["USAGE_COLUMN"])), "r_raw": r_raw})
    log_path = man.get("engine_log")
    if not log_path or not os.path.isabs(log_path):
        cand = [n for n in sorted(os.listdir(run_dir)) if n.endswith(".log") and "sampler" not in n]
        log_path = os.path.join(run_dir, cand[0]) if cand else None
    if log_path and os.path.isfile(log_path):
        for line in open(log_path, encoding="utf-8", errors="replace"):
            line = line.rstrip("\n")
            if "# evict-sampler start" in line or "# mc9-run start" in line: pass
            ts = parse_log_ts(line)
            if ts is None: continue
            run.log_lines.append({"ts": ts, "text": line})
            m = _RUNG_RE.search(line)
            if m: run.transitions.append({"ts": ts, "from": _norm_rung(m.group(1)), "to": _norm_rung(m.group(2)), "raw": line})
    # sampler stop: '# evict-sampler stop' may live in sampler stdout log
    for name in sorted(os.listdir(run_dir)):
        if "sampler" in name and name.endswith(".log"):
            for line in open(os.path.join(run_dir, name), encoding="utf-8", errors="replace"):
                if "evict-sampler stop" in line:
                    ts = parse_log_ts(line)
                    if ts is not None: run.sampler_stop = ts
    return _finish(run, cfg)

def load_run(run_dir, cfg=None):
    cfg = cfg or load_config(run_dir)
    # MC9-R ruling (W13 D1, 2026-12-19): standalone and assembled paths judge
    # IDENTICALLY -- both judge the primary evidence (sampler CSV + engine
    # log + manifest). timeline.json is used only when no raw CSV exists.
    has_csv = any(n.endswith(".csv") for n in os.listdir(run_dir)) if os.path.isdir(run_dir) else False
    tl = os.path.join(run_dir, "timeline.json")
    if os.path.isfile(tl) and not has_csv: return _load_timeline(tl, cfg)
    return _load_raw(run_dir, cfg)

def cap_T(manifest, cfg):
    """(C, R, T) from manifest cap_C_bytes; None if cap missing."""
    C = manifest.get("cap_C_bytes")
    if C is None: return None
    C = float(C)
    R = max(float(cfg["RESERVE_FRAC"]) * C, float(cfg["RESERVE_MIN_GIB"]) * GIB)
    return C, R, C - R

# ---------------------------------------------------------------- helpers
def usage_series(run, T):
    return [(s["ts"], (s["gtt"] / T if s["gtt"] is not None else None)) for s in run.samples]

def _shutdown_patterns(run, cfg):
    pats = run.manifest.get("shutdown_patterns") or cfg["SHUTDOWN_PATTERNS"]
    if isinstance(pats, str): pats = [p.strip() for p in pats.split(",") if p.strip()]
    return [p.lower() for p in pats]

def _is_shutdown(text, pats):
    low = text.lower()
    return any(p in low for p in pats)

def run_alive(run, t, cfg):
    """Spec s6.1: (i) sampler row >= t and sampler end > t; (ii) a non-
    shutdown engine log line > t carrying a progress/token field. Both
    must be proven by evidence; absence proves not-alive."""
    end = run.sampler_end
    if end is None or end <= t: return False
    if not any(s["ts"] >= t for s in run.samples): return False
    pats = _shutdown_patterns(run, cfg)
    fields = [f.strip() for f in str(cfg["PROGRESS_FIELDS"]).split(",") if f.strip()]
    for l in run.log_lines:
        if l["ts"] > t and not _is_shutdown(l["text"], pats) and any(f in l["text"] for f in fields):
            return True
    return False

def _termination_in_window(run, t0, t1, cfg):
    """Spec E4 events in (t0, t1]: sampler stop, last CSV row, shutdown
    line, or manifest t_run_end."""
    ev = []
    if run.sampler_stop is not None and t0 < run.sampler_stop <= t1: ev.append("sampler_stop")
    last = run.last_sample_ts
    if last is not None and t0 < last <= t1: ev.append("last_csv_row")
    pats = _shutdown_patterns(run, cfg)
    if any(t0 < l["ts"] <= t1 and _is_shutdown(l["text"], pats) for l in run.log_lines): ev.append("shutdown_line")
    te = run.manifest.get("t_run_end")
    if te is not None and t0 < float(te) <= t1: ev.append("t_run_end")
    return ev

def segment_coverage(run, a, b):
    """Spec s3.3 on raw primary validity over [a,b]."""
    slots = int(math.floor(b)) - int(math.ceil(a)) + 1
    if slots <= 0: return 0.0, 0.0
    inside = [s for s in run.samples if a <= s["ts"] <= b]
    valid = sum(1 for s in inside if s["r_raw"] is not None)
    maxgap, gap = 0.0, 0.0; prev = None
    for s in inside:
        if s["r_raw"] is None:
            gap = (s["ts"] - prev) if prev is not None else gap + 1.0
            maxgap = max(maxgap, gap)
        else:
            gap = 0.0; prev = s["ts"]
    return valid / slots, maxgap

# ------------------------------------------------------- criterion (e): s6
def check_shed_entry_exit(run, cfg=None):
    cfg = cfg or load_config()
    crit = "(e) shed_entry_exit"
    ct = cap_T(run.manifest, cfg)
    if ct is None or not run.samples:
        return verdict(crit, "INCONCLUSIVE", "MISSING_INPUT", {"source": run.source})
    C, R, T = ct
    if not run.transitions:
        return verdict(crit, "INCONCLUSIVE", "NO_TRANSITION_LOG",
                       {"note": "no parseable event=pressure_rung lines (W3: MC4-contracted, MISSING in source)"})
    # MC9-R ruling (F5/R2, 2026-12-19, per W5 s3.3): primary unavailable for
    # EVERY sample => (e) INCONCLUSIVE, never PASS on usage alone.
    if run.samples and all(s["r_raw"] is None for s in run.samples):
        return verdict(crit, "INCONCLUSIVE", "PRIMARY_UNAVAILABLE", {"source": run.source, "note": "MC9-R F5/R2 ruling"})
    man = run.manifest
    t_lo = float(man.get("t_steady_start", run.samples[0]["ts"]))
    U = usage_series(run, T)
    Umap = dict(U)
    join = float(cfg["JOIN_TOL_S"])
    # usage-gap judgeability (W2 s4: >USAGE_GAP_MAX_S consecutive unavailable)
    run_gap, cur = 0.0, 0.0; prev_ts = None
    for ts, u in U:
        if u is None:
            cur = (ts - prev_ts) if prev_ts is not None else cur + 1.0
            run_gap = max(run_gap, cur)
        else: cur = 0.0; prev_ts = ts
    if run_gap > float(cfg["USAGE_GAP_MAX_S"]):
        return verdict(crit, "INCONCLUSIVE", "COVERAGE", {"usage_gap_s": run_gap})
    def joined_samples(t):
        return [(ts, u) for ts, u in U if abs(ts - t) <= join and u is not None]
    def thrash_at(t):
        w = float(cfg["THRASH_SUSTAIN_S"]); thr = float(cfg["THRASH_PER_S"])
        vals = [s["r"] for s in run.samples if t - w < s["ts"] <= t + join]
        return len(vals) >= int(w) and all(v is not None and v >= thr for v in vals)
    def evict_faults_at(t):
        w = float(cfg["EVICT_FAULT_WINDOW_S"])
        return sum(1 for l in run.log_lines if t - w < l["ts"] <= t and "evict_fault" in l["text"].lower())
    entries, rejected_entries = [], []
    for tr in run.transitions:
        x = tr["to"]
        if x not in ("SHED_1", "SHED_2") or tr["ts"] < t_lo: continue
        if RUNG_ORDER.get(tr["from"], 0) >= RUNG_ORDER[x]: continue
        js = joined_samples(tr["ts"])
        ok = False; via = None
        if x == "SHED_1":
            if any(u >= float(cfg["SHED_1_ENTER_FRAC"]) for _, u in js): ok, via = True, "usage"
            elif thrash_at(tr["ts"]): ok, via = True, "thrash"
        else:
            if any(u >= float(cfg["SHED_2_ENTER_FRAC"]) for _, u in js): ok, via = True, "usage"
            elif evict_faults_at(tr["ts"]) >= int(cfg["EVICT_FAULT_COUNT"]): ok, via = True, "evict_fault"
        (entries if ok else rejected_entries).append(
            {"rung": x, "ts": tr["ts"], "via": via} if ok else
            {"rung": x, "ts": tr["ts"], "reason": "ENTRY_UNCORROBORATED"})
    det = {"T_bytes": T, "entries": entries, "rejected_entries": rejected_entries}
    have1 = any(e["rung"] == "SHED_1" for e in entries)
    have2 = any(e["rung"] == "SHED_2" for e in entries)
    if not have1 and not have2:
        return verdict(crit, "FAIL", "NEVER_ENTERED", det)
    if not have1: return verdict(crit, "FAIL", "ENTRY_MISSING_SHED_1", det)
    if not have2: return verdict(crit, "FAIL", "ENTRY_MISSING_SHED_2", det)
    # ---- exits, E1-E4
    exit_frac = {"SHED_1": float(cfg["SHED_1_EXIT_FRAC"]), "SHED_2": float(cfg["SHED_2_EXIT_FRAC"])}
    nconf = int(cfg["EXIT_CONFIRM_SAMPLES"]); dwell = float(cfg["MIN_DWELL_S"])
    cont = float(cfg["POST_EXIT_CONTINUATION_S"])
    exits, rejected_exits = [], []
    for tr in run.transitions:
        x = tr["from"]
        if x not in ("SHED_1", "SHED_2"): continue
        if RUNG_ORDER.get(tr["to"], 99) >= RUNG_ORDER[x]: continue
        prior = [e for e in entries if e["rung"] == x and e["ts"] < tr["ts"]]
        if not prior:
            rejected_exits.append({"rung": x, "ts": tr["ts"], "reason": "NO_PAIRED_ENTRY"}); continue
        t_e = prior[-1]["ts"]; t_x = tr["ts"]; reasons = []
        # E1: nconf consecutive sub-threshold samples, last joined to t_x, first > t_e
        e1 = False
        seq = [(ts, u) for ts, u in U if u is not None]
        for i in range(len(seq) - nconf + 1):
            win = seq[i:i + nconf]
            if (all(u < exit_frac[x] for _, u in win) and win[0][0] > t_e
                    and abs(win[-1][0] - t_x) <= join):
                e1 = True; break
        if not e1: reasons.append("E1_USAGE_NOT_BELOW_EXIT")
        if t_x - t_e < dwell: reasons.append("E2_DWELL")
        if not run_alive(run, t_x + cont, cfg): reasons.append("E3_NO_CONTINUATION")
        term = _termination_in_window(run, t_x, t_x + cont, cfg)
        if term: reasons.append("EXIT_BY_TERMINATION:" + ",".join(term))
        if reasons:
            rejected_exits.append({"rung": x, "ts": t_x, "to": tr["to"], "reasons": reasons})
        else:
            exits.append({"rung": x, "ts": t_x, "to": tr["to"], "paired_entry_ts": t_e})
    det["exits"] = exits; det["rejected_exits"] = rejected_exits
    ex1 = any(e["rung"] == "SHED_1" for e in exits)
    ex2 = any(e["rung"] == "SHED_2" for e in exits)
    # direct-descent rule (spec s6.3 / R6)
    if ex2 and not ex1:
        for e in exits:
            if e["rung"] == "SHED_2" and e["to"] in ("WATCH", "NORMAL"):
                occupied = any(t["to"] == "SHED_1" and e["paired_entry_ts"] < t["ts"] < e["ts"]
                               for t in run.transitions)
                if not occupied:
                    ex1 = True; det["direct_descent_satisfied_shed1_exit"] = e["ts"]
    if not (ex1 and ex2):
        if any(any(r.startswith("EXIT_BY_TERMINATION") for r in rj.get("reasons", []))
               for rj in rejected_exits):
            return verdict(crit, "FAIL", "EXIT_BY_TERMINATION", det)
        return verdict(crit, "FAIL", "EXIT_MISSING_SHED_1" if ex2 else "EXIT_MISSING_SHED_2", det)
    # final-descent condition
    last_exit = max(exits, key=lambda e: e["ts"])
    later_shed = any(t["ts"] > last_exit["ts"] and t["to"] in ("SHED_1", "SHED_2") for t in run.transitions)
    if last_exit["to"] not in ("WATCH", "NORMAL") or later_shed or not run_alive(run, last_exit["ts"] + dwell, cfg):
        return verdict(crit, "FAIL", "ENDED_IN_SHED", det)
    det["final_descent"] = {"rung_after_last_exit": last_exit["to"], "ts": last_exit["ts"]}
    return verdict(crit, "PASS", "OK", det)

# ------------------------------------------------------- criterion (f): s7
def check_post_trim_return(run, cfg=None, baseline_B=None, shed=None):
    cfg = cfg or load_config()
    crit = "(f) post_trim_return"
    flags = []
    pattern = run.manifest.get("trim_log_pattern")
    if not pattern:
        # Main-chat ruling 2 (2026-12-19, on the MC9-R4 verdict): the trim
        # criterion is NOT APPLICABLE to M5 v1 acceptance -- Gate 0 re-scope
        # (M4 v1 ships shed Tiers A+B only; no trim rung exists); the trim
        # proof obligation transfers to the window-offset program. M5 may
        # PASS without a trim proof. NOT_APPLICABLE is excluded from the
        # aggregation in checker/__main__.py and checker/report.py.
        return verdict(crit, "NOT_APPLICABLE", "TRIM_NOT_APPLICABLE_GATE0_RULING_2026-12-19",
                       {"note": "trim rung excluded from M4 v1 by Gate 0 re-scope; criterion N/A for M5 v1 per main-chat ruling 2 (2026-12-19)"})
    if baseline_B is None:
        return verdict(crit, "INCONCLUSIVE", "BASELINE_UNDEFINED", {})
    B = float(baseline_B)
    trims = [l for l in run.log_lines if pattern in l["text"]]
    if not trims:
        return verdict(crit, "FAIL", "NO_TRIM_LOGGED", {"pattern": pattern})
    t_trim = max(l["ts"] for l in trims)
    man = run.manifest
    w_lo = t_trim + float(cfg["TRIM_SETTLE_S"])
    w_hi = w_lo + float(cfg["POST_TRIM_WINDOW_S"])
    det = {"t_trim": t_trim, "window": [w_lo, w_hi], "B": B}
    t_end = man.get("t_run_end")
    if t_end is not None and w_hi > float(t_end):
        return verdict(crit, "FAIL", "RUN_ENDED_BEFORE_RETURN_PROVEN", det)
    if run.last_sample_ts is None or run.last_sample_ts < w_hi:
        return verdict(crit, "FAIL", "RUN_ENDED_BEFORE_RETURN_PROVEN", det)
    cov, gap = segment_coverage(run, w_lo, w_hi)
    det["coverage"] = cov; det["max_gap_s"] = gap
    if cov < float(cfg["COVERAGE_MIN"]) or gap > float(cfg["GAP_MAX_S"]):
        return verdict(crit, "INCONCLUSIVE", "POST_TRIM_WINDOW_UNJUDGEABLE", det)
    cont = float(cfg["POST_EXIT_CONTINUATION_S"])
    if not run_alive(run, w_hi, cfg) or not run_alive(run, w_hi + cont, cfg):
        # a 'return' only visible because the process ended is not a return
        if _termination_in_window(run, w_lo, w_hi + cont, cfg):
            return verdict(crit, "FAIL", "RUN_ENDED_BEFORE_RETURN_PROVEN", det)
        return verdict(crit, "INCONCLUSIVE", "POST_TRIM_WINDOW_UNJUDGEABLE", det)
    vals = [s["r"] for s in run.samples if w_lo < s["ts"] <= w_hi and s["r"] is not None]
    if not vals:
        return verdict(crit, "INCONCLUSIVE", "POST_TRIM_WINDOW_UNJUDGEABLE", det)
    B_hi = max(B * float(cfg["BASE_TOL_MULT"]), B + float(cfg["BASE_TOL_ABS"]))
    B_lo = max(0.0, B - float(cfg["BASE_TOL_ABS"]))
    med = _median(vals)
    frac_ok = sum(1 for v in vals if v <= B_hi) / len(vals)
    thrash = any(v >= float(cfg["THRASH_PER_S"]) for v in vals)
    det.update({"median": med, "B_hi": B_hi, "B_lo": B_lo, "frac_le_B_hi": frac_ok, "n": len(vals)})
    if med is not None and med < B_lo: flags.append("BELOW_BASELINE")
    if thrash:
        return verdict(crit, "FAIL", "THRASH_IN_POST_TRIM_WINDOW", det, flags)
    if med > B_hi or frac_ok < float(cfg["RETURN_SUSTAIN_FRAC"]):
        return verdict(crit, "FAIL", "RETURN_ABOVE_BASELINE_BAND", det, flags)
    if shed is None:
        shed = check_shed_entry_exit(run, cfg)
    det["shed_verdict"] = shed["verdict"] + ":" + shed["reason"]
    if shed["verdict"] == "FAIL" and shed["reason"] == "ENDED_IN_SHED":
        return verdict(crit, "FAIL", "NOT_DESCENDED", det, flags)
    if shed["verdict"] == "INCONCLUSIVE":
        return verdict(crit, "INCONCLUSIVE", "FINAL_DESCENT_UNJUDGEABLE", det, flags)
    if shed["verdict"] == "FAIL":
        return verdict(crit, "FAIL", "NOT_DESCENDED", det, flags)
    return verdict(crit, "PASS", "OK", det, flags)

# ------------------------------------------------------------- W10 adapter
def evaluate(context):
    """W10-style adapter. context: {run_dir | run, config | cfg,
    baseline_B}. Returns [verdict_e, verdict_f]."""
    cfg = context.get("cfg") or context.get("config") or load_config(context.get("run_dir"))
    run = context.get("run") or load_run(context["run_dir"], cfg)
    B = context.get("baseline_B", context.get("B"))
    e = check_shed_entry_exit(run, cfg)
    f = check_post_trim_return(run, cfg, B, shed=e)
    return [e, f]

CRITERIA = {
    "e": lambda run, cfg, B=None: check_shed_entry_exit(run, cfg),
    "f": lambda run, cfg, B=None: check_post_trim_return(run, cfg, B),
}

if __name__ == "__main__":
    import sys
    rd = sys.argv[1]
    B = float(sys.argv[2]) if len(sys.argv) > 2 else None
    cfg = load_config(rd)
    print(json.dumps(evaluate({"run_dir": rd, "cfg": cfg, "baseline_B": B}), indent=2))

# ------------------------------------------- W10 aggregator interface
# Contract (checker/__main__.py, W10): CRITERIA = [(name, fn), ...] with
# fn(runs, config, timeline) -> {name, verdict, numbers, notes}; names
# 'shed_entry_exit' and 'post_trim_return'. config is series.Config
# (.values/.f/.i); runs is {label: series.RunData}; timeline is W10's
# {label: segment-times} dict (this module reads phases from manifests).
def _cfg_from_w10(config):
    cfg = dict(DEFAULT_CONFIG)
    vals = getattr(config, "values", None)
    if isinstance(vals, dict):
        for k, v in vals.items(): cfg[k] = v
    elif isinstance(config, dict):
        cfg.update(config)
    return cfg

def _waydown_run(runs):
    for label, rd in runs.items():
        m = rd.manifest or {}
        if m.get("waydown_run") in (True, "true", "True", 1): return label, rd
    if "500k" in runs: return "500k", runs["500k"]
    best = None
    for label, rd in runs.items():
        ct = (rd.manifest or {}).get("context_tokens") or 0
        if best is None or ct > best[1]: best = (label, ct, rd)
    return (best[0], best[2]) if best else (None, None)

def _run_from_w10(rd, cfg):
    run = RunData(); run.source = "series.RunData(%s)" % rd.dir
    run.manifest = dict(rd.manifest or {})
    usage = {}
    if rd.csv is not None:
        usage = {ts: vals.get(cfg["USAGE_COLUMN"]) for ts, vals in rd.csv.rows}
    for ts, v in rd.primary_raw:
        run.samples.append({"ts": float(ts), "gtt": usage.get(float(ts)), "r_raw": v})
    # transitions + log lines from the engine log on disk (W3 layout)
    man = run.manifest
    log_path = man.get("engine_log")
    if log_path and not os.path.isabs(log_path): log_path = os.path.join(rd.dir, log_path)
    if not log_path or not os.path.isfile(log_path):
        cand = [n for n in sorted(os.listdir(rd.dir)) if n.endswith(".log") and "sampler" not in n]
        log_path = os.path.join(rd.dir, cand[0]) if cand else None
    if log_path and os.path.isfile(log_path):
        for line in open(log_path, encoding="utf-8", errors="replace"):
            line = line.rstrip("\n")
            ts = parse_log_ts(line)
            if ts is None: continue
            run.log_lines.append({"ts": ts, "text": line})
            mm = _RUNG_RE.search(line)
            if mm: run.transitions.append({"ts": ts, "from": _norm_rung(mm.group(1)), "to": _norm_rung(mm.group(2)), "raw": line})
    return _finish(run, cfg)

def _w10_result(name, v):
    notes = [v["reason"]] + list(v["flags"])
    return {"name": name, "verdict": v["verdict"], "numbers": v["details"], "notes": notes}

def criterion_shed(runs, config, timeline):
    cfg = _cfg_from_w10(config)
    label, rd = _waydown_run(runs)
    if rd is None:
        return {"name": "shed_entry_exit", "verdict": "INCONCLUSIVE", "numbers": {}, "notes": ["MISSING_INPUT: no runs"]}
    run = _run_from_w10(rd, cfg)
    v = check_shed_entry_exit(run, cfg)
    v["details"]["waydown_label"] = label
    return _w10_result("shed_entry_exit", v)

def criterion_return(runs, config, timeline):
    cfg = _cfg_from_w10(config)
    label, rd = _waydown_run(runs)
    if rd is None:
        return {"name": "post_trim_return", "verdict": "INCONCLUSIVE", "numbers": {}, "notes": ["MISSING_INPUT: no runs"]}
    run = _run_from_w10(rd, cfg)
    B = None; bdetail = {}
    try:
        import crit_flat_rise as _fr
        B, bdetail = _fr.compute_baseline(runs, config, timeline)
    except Exception as e:
        bdetail = {"baseline_error": "%s: %s" % (type(e).__name__, e)}
    v = check_post_trim_return(run, cfg, B)
    v["details"]["waydown_label"] = label
    v["details"]["baseline"] = bdetail
    return _w10_result("post_trim_return", v)

# W10 contract form (list of (name, fn)); supersedes the staging dict above.
CRITERIA = [("shed_entry_exit", criterion_shed), ("post_trim_return", criterion_return)]
