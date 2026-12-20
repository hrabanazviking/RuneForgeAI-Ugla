"""MC9 M5 checker -- shared series layer (W10).

Implements W5 spec section (a) / sections 3.1-3.4:
  * CSV loading BY HEADER NAME (W2 sampler contract: never by position;
    '#' comment/marker lines skipped wherever they appear).
  * Raw primary series from `kfd_svm_range_restore_work_per_s`;
    if that column is absent but the cumulative
    `kfd_svm_range_restore_work` column is present, derive per-second
    deltas (spec 3.1 rule 3). Counter decrease => that interval invalid.
  * Validity: a sample is valid iff it parses as a finite number >= 0.
    The literal 'unavailable', empty, non-numeric, negative, NaN, Inf
    are all invalid, identically. NO interpolation / forward-fill /
    zero-fill, ever (spec 3.4 of the series rules / 3.1 rule 4).
  * Smoothing: trailing-window mean R(t_i) = mean of valid R_raw with
    ts in (t_i - SMOOTH_W_S, t_i]; defined iff >= SMOOTH_MIN_VALID
    valid samples in the window (spec 3.2).
  * Coverage / judgeability per segment (spec 3.3): coverage >=
    COVERAGE_MIN and no hole longer than GAP_MAX_S, else the segment
    is not judgeable and dependent criteria are INCONCLUSIVE.
  * A run whose primary is unavailable/absent for EVERY sample is
    flagged PRIMARY_UNAVAILABLE; substitution is forbidden (spec 3.3).

Stdlib only. All thresholds come from Config (sweep.env / spec defaults),
never from bare literals in criterion logic.
"""
import csv, json, math, os

PRIMARY_COL = "kfd_svm_range_restore_work_per_s"
CUMULATIVE_COL = "kfd_svm_range_restore_work"
XCHECK_COL = "kfd_svm_restore_calls_per_s"
USAGE_COL = "mem_info_gtt_used"

# Spec section 8 proposed defaults (PROPOSALS, not ratified -- see notes).
# These are the fallback when sweep.env (W16) does not supply a key.
DEFAULTS = {
    "SMOOTH_W_S": 5.0, "SMOOTH_MIN_VALID": 4,
    "COVERAGE_MIN": 0.95, "GAP_MAX_S": 3.0,
    "THRASH_PER_S": 50.0, "THRASH_SUSTAIN_S": 5.0,
    "BASELINE_WARMUP_S": 30.0, "MIN_STEADY_S": 60.0,
    "FLAT_LEVEL_MULT": 1.5, "FLAT_LEVEL_ABS": 5.0,
    "FLAT_SLOPE_PER_S": 0.05, "FLAT_DRIFT_FRAC": 0.5,
    "RISE_FACTOR": 2.0, "RISE_FLOOR_ABS": 5.0, "RISE_ABS": 10.0,
    "RISE_SUSTAIN_S": 30.0,
    "XCHECK_FLOOR": 5.0, "XCHECK_FACTOR": 3.0,
    "JOIN_TOL_S": 2.0, "EXIT_CONFIRM_SAMPLES": 3,
    "MIN_DWELL_S": 10.0, "POST_EXIT_CONTINUATION_S": 30.0,
    "TRIM_SETTLE_S": 30.0, "POST_TRIM_WINDOW_S": 60.0,
    "BASE_TOL_MULT": 1.5, "BASE_TOL_ABS": 5.0,
    "RETURN_SUSTAIN_FRAC": 0.95,
    "PARAMS_RATIFIED": 0,
}

class Config:
    """Parameter set: DEFAULTS overlaid with sweep.env key=value pairs."""
    def __init__(self, values=None, source="spec-defaults"):
        self.values = dict(DEFAULTS)
        if values:
            self.values.update(values)
        self.source = source
    @classmethod
    def from_env_file(cls, path):
        vals, src = {}, "spec-defaults"
        if path and os.path.isfile(path):
            src = path
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip()
                    if k in DEFAULTS:
                        try: vals[k] = float(v)
                        except ValueError: vals[k] = v
        return cls(vals, src)
    def f(self, key): return float(self.values[key])
    def i(self, key): return int(float(self.values[key]))
    def echo(self): return {k: self.values[k] for k in sorted(self.values)}

def parse_ts(raw):
    """Timestamp: epoch number, or ISO-8601 (the M1 sampler emits ISO
    ts with offset; R4's checker silently dropped every such row --
    n_rows=0 on all legs). Returns epoch float or None."""
    v = parse_number(raw)
    if v is not None: return v
    if raw is None: return None
    try:
        from datetime import datetime
        return datetime.fromisoformat(str(raw).strip()).timestamp()
    except ValueError:
        return None

def parse_number(raw):
    """Spec 3.1 rule 2: finite number >= 0, else None (invalid)."""
    if raw is None: return None
    s = str(raw).strip()
    if not s or s == "unavailable": return None
    try: v = float(s)
    except ValueError: return None
    if not math.isfinite(v) or v < 0: return None
    return v

class CsvData:
    def __init__(self, path):
        self.path = path
        self.columns = []
        self.rows = []            # list of (ts, {col: float|None})
        self.n_duplicate_ts = 0
        self._load()
    def _load(self):
        with open(self.path, newline="") as f:
            lines = [ln for ln in f if not ln.lstrip().startswith("#")]
        rdr = csv.DictReader(lines)
        if rdr.fieldnames is None: return
        self.columns = [c.strip() for c in rdr.fieldnames if c]
        prev = None
        for rec in rdr:
            if rec is None: continue
            ts = parse_ts(rec.get("ts"))
            if ts is None: continue
            if prev is not None and ts <= prev:
                self.n_duplicate_ts += 1
                continue
            prev = ts
            vals = {}
            for c in self.columns:
                if c == "ts": continue
                vals[c] = parse_number(rec.get(c))
            self.rows.append((ts, vals))
    def has(self, col): return col in self.columns
    def raw_series(self, col):
        return [(ts, vals.get(col)) for ts, vals in self.rows]

def primary_series(csvdata):
    """Returns (series, source) where source in {'per_s','cumulative',None}."""
    if csvdata.has(PRIMARY_COL):
        return csvdata.raw_series(PRIMARY_COL), "per_s"
    if csvdata.has(CUMULATIVE_COL):
        cum = csvdata.raw_series(CUMULATIVE_COL)
        out, prev = [], None
        for ts, v in cum:
            if v is None or prev is None or prev[1] is None:
                out.append((ts, None))
            else:
                dt = ts - prev[0]
                d = v - prev[1]
                out.append((ts, (d / dt) if (dt > 0 and d >= 0) else None))
            prev = (ts, v)
        return out, "cumulative"
    return [(ts, None) for ts, _ in csvdata.rows], None

def smooth(raw, cfg):
    """Trailing-window mean (spec 3.2). Returns [(ts, R|None)]."""
    w, minv = cfg.f("SMOOTH_W_S"), cfg.i("SMOOTH_MIN_VALID")
    out, valid = [], []
    for ts, v in raw:
        if v is not None: valid.append((ts, v))
        win = [x for t, x in valid if ts - w < t <= ts]
        out.append((ts, (sum(win) / len(win)) if len(win) >= minv else None))
    return out

def segment_stats(raw, a, b, cfg):
    """Coverage / hole analysis for segment [a,b] on RAW validity (3.3)."""
    seg = [(ts, v) for ts, v in raw if a <= ts <= b]
    n_valid = sum(1 for _, v in seg if v is not None)
    slots = (math.floor(b) - math.ceil(a) + 1) if math.floor(b) >= math.ceil(a) else 0
    coverage = (n_valid / slots) if slots > 0 else 0.0
    hole, run = 0, 0
    prev_ts = None
    for ts, v in seg:
        if prev_ts is not None and ts - prev_ts > 1.5:
            hole = max(hole, int(round(ts - prev_ts)) - 1)
        prev_ts = ts
        if v is None:
            run += 1; hole = max(hole, run)
        else:
            run = 0
    judgeable = coverage >= cfg.f("COVERAGE_MIN") and hole <= cfg.f("GAP_MAX_S")
    return {"a": a, "b": b, "n_rows": len(seg), "n_valid_raw": n_valid,
            "slots": slots, "coverage": coverage, "max_hole_s": hole,
            "judgeable": judgeable}

def defined_in(series, a, b):
    return [(ts, v) for ts, v in series if a <= ts <= b and v is not None]

def median(vals):
    if not vals: return None
    s = sorted(vals); n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

def p95(vals):
    """Nearest-rank p95, no interpolation (spec 4.1)."""
    if not vals: return None
    s = sorted(vals)
    k = max(1, math.ceil(0.95 * len(s)))
    return s[k - 1]

def ols_slope(points):
    if len(points) < 2: return None
    n = len(points)
    mx = sum(t for t, _ in points) / n; my = sum(v for _, v in points) / n
    den = sum((t - mx) ** 2 for t, _ in points)
    if den == 0: return None
    return sum((t - mx) * (v - my) for t, v in points) / den

def max_consecutive_at_least(points, threshold):
    """Longest run of consecutive defined samples each >= threshold."""
    best = cur = 0
    for _, v in points:
        cur = cur + 1 if v >= threshold else 0
        best = max(best, cur)
    return best

def crosscheck_segment(csvdata, smoothed_primary, a, b, cfg):
    """Spec 3.4 divergence over a steady segment. Returns dict with flag."""
    P = median([v for _, v in defined_in(smoothed_primary, a, b)])
    if not csvdata.has(XCHECK_COL):
        return {"flag": "CROSSCHECK_MISSING", "P": P, "X": None}
    xs = smooth(csvdata.raw_series(XCHECK_COL), cfg)
    X = median([v for _, v in defined_in(xs, a, b)])
    if X is None:
        return {"flag": "CROSSCHECK_MISSING", "P": P, "X": None}
    if P is None:
        return {"flag": None, "P": None, "X": X}
    flag = None
    if P >= cfg.f("XCHECK_FLOOR"):
        lo, hi = min(P, X), max(P, X)
        if lo == 0 or hi / lo > cfg.f("XCHECK_FACTOR"):
            flag = "CROSSCHECK_DIVERGENT"
    return {"flag": flag, "P": P, "X": X}

REQUIRED_MANIFEST_FIELDS = ["context_tokens", "cap_C_bytes", "t_load_start",
    "t_steady_start", "t_steady_end", "t_run_end", "waydown_run",
    "trim_log_pattern", "sampler_csv", "engine_log"]

def _coerce(v):
    if isinstance(v, str):
        s = v.strip()
        if s.lower() in ("true", "false"): return s.lower() == "true"
        try: return int(s)
        except ValueError: pass
        try: return float(s)
        except ValueError: return s
    return v

def load_manifest(run_dir):
    """manifest.json (spec section 1) or manifest*.txt key=value (W3)."""
    cand = []
    for name in sorted(os.listdir(run_dir)):
        if name == "manifest.json" or (name.startswith("manifest") and name.endswith((".txt", ".json"))):
            cand.append(os.path.join(run_dir, name))
    for path in cand:
        if path.endswith(".json"):
            with open(path) as f: data = json.load(f)
            if isinstance(data, dict): return data, path
        else:
            data = {}
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"): continue
                    sep = "=" if "=" in line else (":" if ":" in line else None)
                    if not sep: continue
                    k, v = line.split(sep, 1)
                    data[k.strip()] = _coerce(v)
            if data: return data, path
    return None, None

class RunData:
    def __init__(self, run_dir, cfg):
        self.dir = run_dir
        self.manifest, self.manifest_path = load_manifest(run_dir)
        self.label = None; self.csv = None; self.csv_path = None
        self.primary_raw = []; self.primary_source = None
        self.R = []; self.errors = []
        if self.manifest is None:
            self.errors.append("MISSING_MANIFEST"); return
        m = self.manifest
        self.label = m.get("label") or m.get("fixture") or os.path.basename(run_dir.rstrip("/"))
        csv_rel = m.get("sampler_csv")
        if csv_rel:
            p = csv_rel if os.path.isabs(csv_rel) else os.path.join(run_dir, csv_rel)
            if os.path.isfile(p): self.csv_path = p
        if self.csv_path is None:
            for name in sorted(os.listdir(run_dir)):
                if name.endswith(".csv"):
                    self.csv_path = os.path.join(run_dir, name); break
        if self.csv_path is None:
            self.errors.append("MISSING_CSV"); return
        self.csv = CsvData(self.csv_path)
        self.primary_raw, self.primary_source = primary_series(self.csv)
        self.R = smooth(self.primary_raw, cfg)
    @property
    def primary_all_unavailable(self):
        return bool(self.primary_raw) and all(v is None for _, v in self.primary_raw)
    def missing_fields(self):
        if self.manifest is None: return list(REQUIRED_MANIFEST_FIELDS)
        return [k for k in REQUIRED_MANIFEST_FIELDS if k not in self.manifest]

def load_sweep(sweep_dir, cfg):
    """Load every run dir under sweep_dir. Returns (runs, timeline, notes).
    runs: {label: RunData}; timeline: {label: segment time dict} -- the
    shared timeline object passed to every criterion function."""
    runs, notes = {}, []
    entries = []
    if os.path.isfile(os.path.join(sweep_dir, "manifest.json")) or any(n.endswith(".csv") for n in os.listdir(sweep_dir)):
        entries = [sweep_dir]
    else:
        for name in sorted(os.listdir(sweep_dir)):
            p = os.path.join(sweep_dir, name)
            if os.path.isdir(p): entries.append(p)
    for p in entries:
        rd = RunData(p, cfg)
        if rd.label is None: rd.label = os.path.basename(p.rstrip("/"))
        if rd.label in runs: notes.append("duplicate run label: %s" % rd.label)
        runs[rd.label] = rd
    timeline = {}
    for label, rd in runs.items():
        if rd.manifest is None: continue
        m = rd.manifest
        try:
            timeline[label] = {
                "load": (float(m["t_load_start"]), float(m["t_steady_start"])),
                "steady": (float(m["t_steady_start"]), float(m["t_steady_end"])),
                "steady_prime": (float(m["t_steady_start"]) + cfg.f("BASELINE_WARMUP_S"), float(m["t_steady_end"])),
                "waydown": (float(m["t_steady_end"]), float(m["t_run_end"])),
            }
        except (KeyError, TypeError, ValueError):
            notes.append("run %s: phase times unusable" % label)
    return runs, timeline, notes
