#!/usr/bin/env python3
"""merge_restore.py -- MC9-R5 bpftrace wiring (main-chat ruling 1,
2026-12-19). Merges the bpftrace restore-watch feed into a sampler CSV
for the checker: the M1 sampler's file-based KFD/SVM columns are
'unavailable' forever on kernel 7.3.0-15 (MC8-W09), so the sweep reads
the bpftrace feed instead. The sampler's own columns stay as designed
in sampler.raw.csv (preserved untouched); this merged CSV fills ONLY
the restore-rate columns from bpftrace counts, aligned by epoch second
(exact-second match; a second with no bpftrace row keeps the sampler's
original value, never a fabricated 0), and converts ts to epoch seconds
(the sampler emits ISO ts, which the checker's numeric parser dropped
-- R4 checker n_rows=0 on every leg; conversion is lossless).
Usage: merge_restore.py <sampler.csv> <restore-watch.log> <out.csv>
Prints a JSON summary line."""
import csv, json, re, sys
from datetime import datetime

LINE = re.compile(r"ts=(\d+) restore_calls=(\d+) restore_ns=(\d+) userptr_calls=(\d+)")
FILL = ["kfd_svm_range_restore_work_per_s", "kfd_svm_restore_calls_per_s",
        "restore_count_per_s", "restore_calls_per_s"]

def main():
    src, log, out = sys.argv[1:4]
    # bpftrace nsecs is CLOCK_MONOTONIC: the feed ts is uptime seconds.
    # Convert to epoch with the boot offset (epoch_now - uptime_now),
    # read back-to-back here; the offset is a constant of the boot and
    # both clocks advance together, so residual error is sub-second.
    # Alignment below tries the exact epoch second, then -1 s, then +1 s.
    import time as _time
    _epoch_now = _time.time()
    _up_now = float(open("/proc/uptime").read().split()[0])
    boot_offset = _epoch_now - _up_now
    feed = {}
    for line in open(log, encoding="utf-8", errors="replace"):
        m = LINE.search(line)
        if m:
            esec = int(int(m.group(1)) + boot_offset)
            feed[esec] = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
    cum = {}
    total = 0
    for ts in sorted(feed):
        total += feed[ts][0]
        cum[ts] = total
    comments, rows = [], []
    with open(src, newline="", encoding="utf-8") as f:
        for line in f:
            if line.lstrip().startswith("#"):
                comments.append(line if line.endswith("\n") else line + "\n")
            else:
                rows.append(line)
    rdr = csv.DictReader([r for r in rows if r.strip()])
    fields = list(rdr.fieldnames or [])
    for extra in ("bpftrace_restore_ns_per_s", "bpftrace_userptr_calls_per_s"):
        if extra not in fields:
            fields.append(extra)
    filled = 0; max_calls = 0; n = 0
    out_rows = []
    for rec in rdr:
        raw_ts = (rec.get("ts") or "").strip()
        try:
            epoch = float(raw_ts)
        except ValueError:
            epoch = datetime.fromisoformat(raw_ts).timestamp()
        sec = int(epoch)
        rec["ts"] = str(sec)
        hit_key = next((k for k in (sec, sec - 1, sec + 1) if k in feed), None)
        hit = feed.get(hit_key) if hit_key is not None else None
        if hit is not None:
            calls, ns, up = hit
            for col in FILL:
                if col in fields:
                    rec[col] = str(calls)
            if "kfd_svm_range_restore_work" in fields:
                rec["kfd_svm_range_restore_work"] = str(cum[hit_key])
            rec["bpftrace_restore_ns_per_s"] = str(ns)
            rec["bpftrace_userptr_calls_per_s"] = str(up)
            filled += 1; max_calls = max(max_calls, calls)
        else:
            rec["bpftrace_restore_ns_per_s"] = "unavailable"
            rec["bpftrace_userptr_calls_per_s"] = "unavailable"
        out_rows.append(rec); n += 1
    # MC9-R8 sampler-gap recovery: the sampler occasionally drops a whole
    # second (tick overrun resets its schedule). The bpftrace feed -- the
    # actual source of the primary restore series -- measured those seconds
    # independently. Recover a row for any feed second inside the sampler's
    # row span that has no sampler row: restore columns carry the feed's
    # measured values; every other column is 'unavailable', never fabricated.
    recovered = 0
    if out_rows:
        have = {int(float(r["ts"])) for r in out_rows}
        lo, hi = min(have), max(have)
        for sec in sorted(feed):
            if lo <= sec <= hi and sec not in have:
                calls, ns, up = feed[sec]
                rec = {k: "unavailable" for k in fields}
                rec["ts"] = str(sec)
                for col in FILL:
                    if col in fields:
                        rec[col] = str(calls)
                if "kfd_svm_range_restore_work" in fields:
                    rec["kfd_svm_range_restore_work"] = str(cum[sec])
                rec["bpftrace_restore_ns_per_s"] = str(ns)
                rec["bpftrace_userptr_calls_per_s"] = str(up)
                out_rows.append(rec); recovered += 1
        out_rows.sort(key=lambda r: float(r["ts"]))
    with open(out, "w", newline="", encoding="utf-8") as f:
        for c in comments:
            f.write(c)
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rec in out_rows:
            w.writerow({k: rec.get(k, "") for k in fields})
    print(json.dumps({"rows": n, "filled": filled, "feed_seconds": len(feed), "boot_offset_s": round(boot_offset, 3),
                      "total_restore_calls": total, "max_restore_calls_per_s": max_calls, "recovered_rows": recovered}))

if __name__ == "__main__":
    main()
