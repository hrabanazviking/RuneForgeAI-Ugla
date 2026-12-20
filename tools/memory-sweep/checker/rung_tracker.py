#!/usr/bin/env python3
"""
rung_tracker.py -- rung-timeline evidence tracker (MC9 / W9, staging).

EVIDENCE TOOL ONLY: this program reconstructs what the evidence in one
run directory shows (rung transitions, usage fractions, dwell intervals,
entry/exit evidence). It is IMPOSSIBLE for it to emit a PASS/FAIL verdict:
verdicts belong to the criteria modules implementing the ratified
criteria spec, not to this tracker. This program contains no verdict
logic and its outputs contain no verdict fields.

Inputs (one run directory, per W2_SAMPLER_CONTRACT / W3_LOG_CONTRACT):
  - sampler CSV (W2 column set; selected by header name, never position)
  - engine log (W3 Logger lines; event=pressure_rung transitions)
  - manifest (JSON, or simple key=value / key: value text/YAML subset)
    carrying at least the configured cap: cap_C_bytes (aliases CAP,
    cap_bytes, C, cap). CAP is ALWAYS read from the manifest/config;
    it is never hard-coded.

Derived budget (Vince formula, W5 spec section 1/6):
  R = max(0.12*C, 6 GiB);  T = C - R;  usage fraction U = gtt_used / T.

Join / evidence rules implemented (W5 spec section 6, esp. (e)):
  - JOIN_TOL_S = 2 s time join between log transitions and sampler rows.
  - Entry counts only with sampler corroboration within the join window
    (SHED_1: U>=0.92; SHED_2: U>=0.95; WATCH: U>0.85; NORMAL exit side
    handled as a downward transition). Uncorroborated entries are
    reported as ENTRY_UNCORROBORATED and do not count as entries.
  - Exit counts only if ALL of E1-E4 hold:
      E1  3 consecutive sampler samples with U < exit threshold of the
          rung (SHED_1 0.82, SHED_2 0.85, WATCH 0.78), the last joined
          to the transition time, the first after the paired entry.
      E2  dwell t_exit - t_entry >= MIN_DWELL_S (10 s).
      E3  run-alive evidence at t_exit + 30 s (sampler still sampling
          and a non-shutdown engine progress line after that time).
      E4  no termination in (t_exit, t_exit+30 s]: sampler stop marker,
          last CSV row, shutdown/exit/crash log line, or manifest
          t_run_end. Otherwise the transition is classified
          EXIT_BY_TERMINATION and does not count as an exit.
  - Direct-descent rule: a counted SHED_2->WATCH or SHED_2->NORMAL exit
    also satisfies the SHED_1 exit requirement iff SHED_1 was never
    occupied on the way down after that SHED_2 entry.
  - Unavailable discipline (W2): the literal 'unavailable' (also empty /
    non-numeric / negative / NaN / Inf for a numeric cell) is missing
    data, never 0, never an error, never invented. Rows with no usable
    mem_info_gtt_used have usage_frac_T = null and are flagged.
  - Never invent a transition: a sampler usage crossing of an entry
    threshold with no log transition within JOIN_TOL_S is reported as
    UNLOGGED_USAGE_CROSSING, not as a transition.
  - Rung-token spelling ambiguity (W3 section 2.1, MC4): BOTH spellings
    are accepted -- NORMAL/WATCH/SHED_1/SHED_2 and
    kNormal/kWatch/kShed1/kShed2 -- normalised internally to the first
    set, and the spellings actually seen are recorded in the output.

Outputs (written into the run directory, or --out-dir):
  timeline.tsv, timeline.json
"""
import csv, json, math, os, re, sys
from datetime import datetime, timezone

GIB = 2**30
JOIN_TOL_S = 2.0
EXIT_CONFIRM_SAMPLES = 3
MIN_DWELL_S = 10.0
POST_EXIT_CONTINUATION_S = 30.0
ENTRY_THRESH = {"WATCH": 0.85, "SHED_1": 0.92, "SHED_2": 0.95}
EXIT_THRESH = {"WATCH": 0.78, "SHED_1": 0.82, "SHED_2": 0.85}
RUNG_ORDER = {"NORMAL": 0, "WATCH": 1, "SHED_1": 2, "SHED_2": 3}
SPELLINGS = {
    "NORMAL": "NORMAL", "WATCH": "WATCH", "SHED_1": "SHED_1", "SHED_2": "SHED_2",
    "kNormal": "NORMAL", "kWatch": "WATCH", "kShed1": "SHED_1", "kShed2": "SHED_2",
}
SHUTDOWN_PATTERNS = ["event=shutdown_requested", "event=terminated", "event=shutdown", "crash", "segfault"]
PROGRESS_TOKENS = ["generated_tokens", "prompt_tokens", "tokens=", "event=completed"]

def parse_number(v):
    if v is None: return None
    s = str(v).strip()
    if s == "" or s.lower() == "unavailable": return None
    try: x = float(s)
    except ValueError: return None
    if math.isnan(x) or math.isinf(x) or x < 0: return None
    return x

def load_manifest(run_dir):
    cands = []
    for n in sorted(os.listdir(run_dir)):
        low = n.lower()
        if "manifest" in low and low.rsplit(".",1)[-1] in ("json","yaml","yml","txt","md"):
            cands.append(os.path.join(run_dir,n))
    manifest = {}; path = None
    for p in cands:
        try:
            txt = open(p, encoding="utf-8", errors="replace").read()
        except OSError: continue
        if txt.lstrip().startswith("{"):
            try: manifest = json.loads(txt); path = p; break
            except ValueError: pass
        m = {}
        for line in txt.splitlines():
            line = line.strip().lstrip("#").strip()
            mm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*(.+?)\s*$", line)
            if mm: m[mm.group(1)] = mm.group(2).strip().strip('"')
        if m: manifest = m; path = p; break
    return manifest, path

def manifest_cap(manifest):
    for k in ("cap_C_bytes","cap_c_bytes","CAP","cap_bytes","cap","C","cap_C"):
        if k in manifest:
            v = parse_number(manifest[k])
            if v: return int(v), k
    return None, None

def manifest_float(manifest, key):
    v = parse_number(manifest.get(key)) if key in manifest else None
    return v

def find_files(run_dir, manifest):
    csv_path = log_path = None
    def resolve(name):
        if not name: return None
        p = name if os.path.isabs(name) else os.path.join(run_dir, os.path.basename(str(name)))
        return p if os.path.exists(p) else None
    csv_path = resolve(manifest.get("sampler_csv"))
    log_path = resolve(manifest.get("engine_log"))
    names = sorted(os.listdir(run_dir))
    if not csv_path:
        for n in names:
            if n.endswith(".csv"): csv_path = os.path.join(run_dir,n); break
    if not log_path:
        for n in names:
            if n.startswith("engine-") and n.endswith(".log"): log_path = os.path.join(run_dir,n); break
    if not log_path:
        for n in names:
            if n.endswith(".log") and "sampler" not in n: log_path = os.path.join(run_dir,n); break
    return csv_path, log_path

def parse_sampler(csv_path):
    rows = []; unavailable_counts = {}; total = 0
    if not csv_path: return rows, unavailable_counts, 0
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        for raw in f:
            if raw.lstrip().startswith("#"): continue
            break
        f.seek(0)
        lines = [l for l in f if not l.lstrip().startswith("#")]
    if not lines: return rows, unavailable_counts, 0
    import io
    rdr = csv.DictReader(io.StringIO("".join(lines)))
    for rec in rdr:
        total += 1
        ts = parse_number(rec.get("ts"))
        if ts is None: continue
        for col, val in rec.items():
            if val is not None and str(val).strip().lower() == "unavailable":
                unavailable_counts[col] = unavailable_counts.get(col, 0) + 1
        rows.append({"ts": ts, "mem_info_gtt_used": parse_number(rec.get("mem_info_gtt_used"))})
    rows.sort(key=lambda r: r["ts"])
    return rows, unavailable_counts, total

LOG_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})")
RUNG_RE = re.compile(r"event=pressure_rung\s+from=(\S+)\s+to=(\S+)(?:\s+used_frac=(\S+))?(?:\s+psi_some=(\S+))?")

def parse_log_ts(line):
    m = LOG_TS_RE.match(line)
    if m:
        try:
            dt = datetime.strptime(m.group(1)+" "+m.group(2), "%Y-%m-%d %H:%M:%S")
            return dt.timestamp()  # local time: Logger uses box local system_clock (W3)
        except ValueError: return None
    m2 = re.match(r"^(\d{10}(?:\.\d+)?)\b", line)
    if m2: return float(m2.group(1))
    return None

def parse_log(log_path):
    transitions = []; spellings_seen = []; other_lines = []
    sampler_start = sampler_stop = None
    if not log_path: return transitions, spellings_seen, other_lines, sampler_start, sampler_stop
    for line in open(log_path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        if "# evict-sampler start" in line: sampler_start = parse_log_ts(line)
        if "# evict-sampler stop" in line: sampler_stop = parse_log_ts(line)
        ts = parse_log_ts(line)
        m = RUNG_RE.search(line)
        if m and m.group(1) in SPELLINGS and m.group(2) in SPELLINGS:
            for tok in (m.group(1), m.group(2)):
                if tok not in spellings_seen: spellings_seen.append(tok)
            transitions.append({"ts": ts, "from_raw": m.group(1), "to_raw": m.group(2),
                "from": SPELLINGS[m.group(1)], "to": SPELLINGS[m.group(2)],
                "used_frac_logged": parse_number(m.group(3)), "psi_some": parse_number(m.group(4)),
                "raw_line": line})
        elif ts is not None:
            other_lines.append({"ts": ts, "line": line})
    transitions.sort(key=lambda t: (t["ts"] is None, t["ts"] or 0))
    return transitions, spellings_seen, other_lines, sampler_start, sampler_stop

def iso(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() if ts is not None else ""

def joined_samples(rows, t):
    return [r for r in rows if t is not None and abs(r["ts"] - t) <= JOIN_TOL_S]

def run_alive(rows, other_lines, t, sampler_stop_ts, last_row_ts):
    sampler_ok = any(r["ts"] >= t for r in rows) and ((sampler_stop_ts or last_row_ts or 0) > t)
    progress_ok = any(l["ts"] > t and not any(p in l["line"].lower() for p in SHUTDOWN_PATTERNS)
                      and any(tok in l["line"] for tok in PROGRESS_TOKENS) for l in other_lines)
    return bool(sampler_ok and progress_ok), sampler_ok, progress_ok

def main(argv):
    if len(argv) < 2:
        print("usage: rung_tracker.py <run_dir> [--out-dir DIR]", file=sys.stderr); return 2
    run_dir = argv[1]
    out_dir = run_dir
    if "--out-dir" in argv: out_dir = argv[argv.index("--out-dir")+1]
    os.makedirs(out_dir, exist_ok=True)
    manifest, manifest_path = load_manifest(run_dir)
    cap, cap_key = manifest_cap(manifest)
    csv_path, log_path = find_files(run_dir, manifest)
    flags = []
    if cap is None:
        flags.append("CAP_UNAVAILABLE: manifest carries no cap field; T and usage fractions unavailable")
        R = T = None
    else:
        R = max(0.12 * cap, 6 * GIB); T = cap - R
    rows, unavail, total_rows = parse_sampler(csv_path)
    for r in rows:
        r["usage_frac_T"] = (r["mem_info_gtt_used"] / T) if (T and r["mem_info_gtt_used"] is not None) else None
    transitions, spellings_seen, other_lines, s_start, s_stop = parse_log(log_path)
    if not rows: flags.append("SAMPLER_ROWS_UNAVAILABLE")
    if csv_path is None: flags.append("SAMPLER_CSV_UNAVAILABLE")
    if log_path is None: flags.append("ENGINE_LOG_UNAVAILABLE")
    if not transitions: flags.append("NO_TRANSITION_LOG: no parseable event=pressure_rung lines")
    t_run_end = manifest_float(manifest, "t_run_end")
    last_row_ts = rows[-1]["ts"] if rows else None
    # --- dwell intervals from logged transitions ---
    dwells = []; cur = "NORMAL"; cur_start = rows[0]["ts"] if rows else (transitions[0]["ts"] if transitions else None)
    for tr in transitions:
        if cur_start is not None and tr["ts"] is not None:
            dwells.append({"rung": cur, "start_ts": cur_start, "end_ts": tr["ts"], "duration_s": tr["ts"]-cur_start})
        cur = tr["to"]; cur_start = tr["ts"]
    if cur_start is not None and last_row_ts is not None and last_row_ts >= cur_start:
        dwells.append({"rung": cur, "start_ts": cur_start, "end_ts": last_row_ts, "duration_s": last_row_ts-cur_start, "open_ended": True})
    # --- entry / exit evidence table (spec section 6.2 / 6.3) ---
    events = []; last_entry = {}
    shed1_exit_satisfied_by_descent = False
    for i, tr in enumerate(transitions):
        frm, to, t = tr["from"], tr["to"], tr["ts"]
        if RUNG_ORDER.get(to, 0) > RUNG_ORDER.get(frm, 0):  # entry (upward)
            ev = {"kind": "entry", "ts": t, "from": frm, "to": to, "classification": "ENTRY_UNCORROBORATED", "evidence": {}}
            if to in ENTRY_THRESH:
                js = joined_samples(rows, t)
                corr = any(r["usage_frac_T"] is not None and r["usage_frac_T"] >= ENTRY_THRESH[to] for r in js)
                ev["evidence"] = {"join_window_samples": len(js), "threshold": ENTRY_THRESH[to], "corroborated": corr}
                if corr:
                    ev["classification"] = "ENTRY_CORROBORATED"; last_entry[to] = t
                else: ev["evidence"]["flag"] = "ENTRY_UNCORROBORATED"
            else:
                ev["classification"] = "ENTRY_RECORDED"; last_entry[to] = t
            events.append(ev)
        elif RUNG_ORDER.get(to, 0) < RUNG_ORDER.get(frm, 0):  # exit (downward)
            ev = {"kind": "exit", "ts": t, "from": frm, "to": to, "classification": "EXIT_UNCONFIRMED", "evidence": {}}
            t_e = last_entry.get(frm)
            # E1
            e1 = False
            if frm in EXIT_THRESH and t is not None:
                thr = EXIT_THRESH[frm]
                for j in range(len(rows)):
                    win = rows[j:j+EXIT_CONFIRM_SAMPLES]
                    if len(win) < EXIT_CONFIRM_SAMPLES: break
                    if all(r["usage_frac_T"] is not None and r["usage_frac_T"] < thr for r in win):
                        last = win[-1]["ts"]
                        if abs(last - t) <= JOIN_TOL_S and (t_e is None or win[0]["ts"] > t_e): e1 = True; break
            e2 = (t is not None and t_e is not None and (t - t_e) >= MIN_DWELL_S)
            alive, s_ok, p_ok = run_alive(rows, other_lines, (t or 0) + POST_EXIT_CONTINUATION_S, s_stop, last_row_ts)
            e3 = alive
            term = False; term_reasons = []
            if t is not None:
                hi = t + POST_EXIT_CONTINUATION_S
                if s_stop is not None and t < s_stop <= hi: term = True; term_reasons.append("sampler_stop_marker")
                if last_row_ts is not None and t < last_row_ts <= hi: pass
                if last_row_ts is not None and last_row_ts <= hi and last_row_ts > t: term = True; term_reasons.append("last_sampler_row_in_window")
                for l in other_lines:
                    if t < l["ts"] <= hi and any(p in l["line"].lower() for p in SHUTDOWN_PATTERNS): term = True; term_reasons.append("shutdown_log_line")
                if t_run_end is not None and t < t_run_end <= hi: term = True; term_reasons.append("manifest_t_run_end")
            e4 = not term
            ev["evidence"] = {"E1_usage_below_exit_threshold": e1, "E2_min_dwell": e2,
                "E3_run_alive_after": e3, "E3_sampler_ok": s_ok, "E3_progress_ok": p_ok,
                "E4_not_termination": e4, "termination_reasons": term_reasons, "paired_entry_ts": t_e}
            if term and not (e1 and e2 and e3):
                ev["classification"] = "EXIT_BY_TERMINATION"
            elif e1 and e2 and e3 and e4:
                ev["classification"] = "EXIT_COUNTED"
                if frm == "SHED_2" and to in ("WATCH", "NORMAL"):
                    # direct-descent: was SHED_1 occupied on the way down after this SHED_2 entry?
                    occupied = any(d["rung"] == "SHED_1" and t_e is not None and d["start_ts"] >= t_e and d["end_ts"] <= t for d in dwells)
                    ev["evidence"]["direct_descent"] = True
                    ev["evidence"]["shed1_occupied_on_way_down"] = occupied
                    if not occupied: shed1_exit_satisfied_by_descent = True
            else:
                ev["classification"] = "EXIT_NOT_COUNTED"
            events.append(ev)
            if ev["classification"] == "EXIT_COUNTED": last_entry.pop(frm, None)
            if to != "NORMAL" and t is not None: last_entry[to] = t  # descending into a rung is its entry for later pairing
    # --- unlogged usage crossings ---
    crossings = []; prev_implied = None
    for r in rows:
        u = r["usage_frac_T"]
        if u is None: continue
        implied = "SHED_2" if u >= 0.95 else "SHED_1" if u >= 0.92 else "WATCH" if u > 0.85 else "NORMAL"
        if prev_implied is not None and RUNG_ORDER[implied] > RUNG_ORDER[prev_implied]:
            near = any(tr["ts"] is not None and abs(tr["ts"] - r["ts"]) <= JOIN_TOL_S and tr["to"] == implied for tr in transitions)
            if not near:
                crossings.append({"ts": r["ts"], "from_implied": prev_implied, "to_implied": implied,
                    "usage_frac_T": u, "classification": "UNLOGGED_USAGE_CROSSING"})
        prev_implied = implied
    out = {"tool": "rung_tracker.py", "note": "Evidence reconstruction only; no verdict is emitted by this tool.",
        "run_dir": os.path.abspath(run_dir), "manifest": manifest_path, "cap_C_bytes": cap, "cap_field": cap_key,
        "reserve_R_bytes": R, "budget_T_bytes": T, "sampler_csv": csv_path, "engine_log": log_path,
        "rung_spellings_seen": spellings_seen, "global_flags": flags,
        "sampler_rows_total": total_rows, "unavailable_counts": unavail,
        "sampler_rows": [{"ts": r["ts"], "ts_iso": iso(r["ts"]), "mem_info_gtt_used": r["mem_info_gtt_used"], "usage_frac_T": r["usage_frac_T"]} for r in rows],
        "transitions": [{**tr, "ts_iso": iso(tr["ts"])} for tr in transitions],
        "dwell_intervals": dwells, "events": events, "unlogged_usage_crossings": crossings,
        "shed1_exit_satisfied_by_direct_descent": shed1_exit_satisfied_by_descent}
    with open(os.path.join(out_dir, "timeline.json"), "w") as f: json.dump(out, f, indent=2)
    with open(os.path.join(out_dir, "timeline.tsv"), "w") as f:
        f.write("kind\tts_epoch\tts_iso\tfrom_rung\tto_rung\tusage_frac_T\tclassification\tdetail\n")
        for r in rows:
            f.write(f"sampler_row\t{r['ts']}\t{iso(r['ts'])}\t\t\t{'' if r['usage_frac_T'] is None else round(r['usage_frac_T'],6)}\t{'' if r['usage_frac_T'] is not None else 'USAGE_UNAVAILABLE'}\tmem_info_gtt_used={r['mem_info_gtt_used']}\n")
        for tr in transitions:
            f.write(f"transition\t{tr['ts']}\t{iso(tr['ts'])}\t{tr['from']}\t{tr['to']}\t{'' if tr['used_frac_logged'] is None else tr['used_frac_logged']}\tLOGGED_TRANSITION\tspelling_from={tr['from_raw']} spelling_to={tr['to_raw']}\n")
        for d in dwells:
            f.write(f"dwell\t{d['start_ts']}\t{iso(d['start_ts'])}\t{d['rung']}\t\t\tDWELL duration_s={d['duration_s']}\tend_ts={d['end_ts']}\n")
        for e in events:
            f.write(f"event\t{e['ts']}\t{iso(e['ts'])}\t{e['from']}\t{e['to']}\t\t{e['classification']}\t{json.dumps(e['evidence'])}\n")
        for c in crossings:
            f.write(f"crossing\t{c['ts']}\t{iso(c['ts'])}\t{c['from_implied']}\t{c['to_implied']}\t{round(c['usage_frac_T'],6)}\tUNLOGGED_USAGE_CROSSING\tno log transition within 2 s\n")
    print(f"wrote timeline.tsv/timeline.json cap={cap} T={T} rows={len(rows)} transitions={len(transitions)} events={len(events)} crossings={len(crossings)}")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))
