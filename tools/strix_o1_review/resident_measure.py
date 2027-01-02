#!/usr/bin/env python3
"""Finite, read-only cgroup v2 measurement and offline receipt validation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

DURATION = 86400
INTERVAL = 60
MAX_ROWS = 1441
MAX_RECEIPT = 32 * 1024 * 1024
STAT = ("anon", "file", "shmem", "kernel", "inactive_file", "active_file", "slab_reclaimable")
EVENTS = ("low", "high", "max", "oom", "oom_kill")
ROOT = Path("/sys/fs/cgroup")
def bootclock():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)
def hash_text(s):
    return hashlib.sha256(s.encode()).hexdigest()
def read_text(p):
    # Fixed kernel pseudo-files only; never follow a workload-supplied filename.
    with p.open("r", encoding="ascii") as f:
        s = f.read(65537)
    if len(s) > 65536:
        raise ValueError("oversized kernel file")
    return s.strip()
def number(s):
    if not re.fullmatch(r"[0-9]+", s):
        raise ValueError("invalid counter")
    return int(s)
def kv(text):
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2 or parts[0] in out:
            raise ValueError("invalid key-value counter")
        out[parts[0]] = number(parts[1])
    return out
def pressure(text):
    out = {}
    for line in text.splitlines():
        fields = line.split()
        if fields[0] not in ("some", "full") or fields[0] in out:
            raise ValueError("invalid PSI")
        vals = dict(x.split("=", 1) for x in fields[1:])
        out[fields[0]] = number(vals["total"])
    if set(out) != {"some", "full"}:
        raise ValueError("missing PSI")
    return out
def select(d, keys):
    return {k:d.get(k) for k in keys}
def unit_spec(s):
    scope, sep, unit = s.partition(":")
    if not sep or scope not in ("system", "user") or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*\.service", unit):
        raise ValueError("expected system:NAME.service or user:NAME.service")
    return scope, unit
def systemd(scope, unit):
    cmd = ["systemctl"] + (["--user"] if scope == "user" else [])
    cmd += ["show", "--no-pager", "-p", "Id", "-p", "ControlGroup", "-p", "ActiveState", "-p", "InvocationID", unit]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=2, check=True)
    if len(result.stdout) > 4096:
        raise ValueError("oversized unit receipt")
    d = dict(line.split("=", 1) for line in result.stdout.splitlines())
    if d["Id"] != unit or not d["ControlGroup"] or not d["InvocationID"] or d["ActiveState"] != "active":
        raise ValueError("unit identity inactive/unresolved")
    raw = d["ControlGroup"]
    if not raw.startswith("/") or raw == "/" or ".." in Path(raw).parts:
        raise ValueError("invalid cgroup path")
    p = (ROOT / raw.lstrip("/")).resolve(strict=True)
    if ROOT not in p.parents:
        raise ValueError("cgroup escape")
    return p, d["InvocationID"]
def limit(p):
    s = read_text(p)
    return "max" if s == "max" else number(s)
def optional_peak(p):
    try:
        return number(read_text(p / "memory.peak"))
    except FileNotFoundError:
        return None
def one_unit(scope, unit, resolver=systemd):
    p, invocation = resolver(scope, unit)
    st = p.stat()
    identity = hash_text(str(p) + ":" + str(st.st_dev) + ":" + str(st.st_ino) + ":" + invocation)
    start = bootclock()
    # Memory fields are hierarchical; never enumerate PIDs or process details.
    row = {"id":identity, "current":number(read_text(p / "memory.current")),
           "peak":optional_peak(p), "stat":select(kv(read_text(p / "memory.stat")), STAT),
           "events":select(kv(read_text(p / "memory.events")), EVENTS),
           "psi":pressure(read_text(p / "memory.pressure")),
           "high":limit(p / "memory.high"), "max":limit(p / "memory.max")}
    # Re-resolve identity after sample to reject a restart during reads.
    p2, invocation2 = resolver(scope, unit)
    st2 = p2.stat()
    if (p2, invocation2, st2.st_dev, st2.st_ino) != (p, invocation, st.st_dev, st.st_ino):
        raise ValueError("unit restarted while reading")
    if any(row["stat"][k] is None for k in ("anon","file","shmem")) or any(v is None for v in row["events"].values()):
        raise ValueError("required counters missing")
    row["read_ns"] = bootclock() - start
    return row, p
def host():
    mem = {}
    for l in read_text(Path("/proc/meminfo")).splitlines():
        k, v = l.split(":", 1)
        if k in ("MemAvailable","MemTotal"):
            n, u = v.split()
            if u != "kB":
                raise ValueError("invalid meminfo unit")
            mem[k] = number(n) * 1024
    if set(mem) != {"MemAvailable","MemTotal"}:
        raise ValueError("missing meminfo")
    return {"mem_available":mem["MemAvailable"],"mem_total":mem["MemTotal"],
            "psi":pressure(read_text(Path("/proc/pressure/memory")))}
def sample(units, emit):
    if not (ROOT / "cgroup.controllers").is_file():
        raise ValueError("cgroup v2 required")
    boot = hash_text(read_text(Path("/proc/sys/kernel/random/boot_id")))
    start = bootclock()
    emit({"kind":"header", "version":1, "boot":boot,"start":start,"duration_s":DURATION,
          "interval_s":INTERVAL,"units":[s+":"+u for s,u in units]})
    slots = 0
    while True:
        target = start + slots * INTERVAL * 10**9
        delay = target - bootclock()
        if delay > 0:
            time.sleep(delay / 10**9)
        now = bootclock()
        # Do not backfill missed slots, including suspend gaps.
        slot = min(MAX_ROWS-1, (now-start)//(INTERVAL*10**9))
        if slot < slots:
            continue
        units_data, paths = {}, []
        for scope, unit in units:
            try:
                row,p = one_unit(scope, unit)
                units_data[scope+":"+unit] = row
                paths.append(p)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError):
                units_data[scope+":"+unit] = {"error":"missing, inactive, restarted, inaccessible or malformed unit"}
        overlap = any(a==b or a in b.parents or b in a.parents for i,a in enumerate(paths) for b in paths[i+1:])
        try:
            h = host()
        except (OSError, ValueError, KeyError):
            h = {"error":"host counters unavailable"}
        emit({"kind":"sample","slot":slot,"time":now,"end":bootclock(),"units":units_data,
              "host":h,"overlap":overlap})
        if slot == MAX_ROWS-1 or bootclock() >= start+DURATION*10**9:
            break
        slots = slot+1
    emit({"kind":"footer","boot":hash_text(read_text(Path("/proc/sys/kernel/random/boot_id"))),"end":bootclock()})
def int_nonneg(x):
    return type(x) is int and x>=0
def check_row(row):
    return (isinstance(row,dict) and isinstance(row.get("id"),str) and len(row["id"])==64
            and int_nonneg(row.get("current")) and (row.get("peak") is None or int_nonneg(row["peak"]))
            and all(int_nonneg(row.get("stat",{}).get(k)) for k in ("anon","file","shmem"))
            and all(int_nonneg(row.get("events",{}).get(k)) for k in EVENTS)
            and all(int_nonneg(row.get("psi",{}).get(k)) for k in ("some","full"))
            and all(row.get(k)=="max" or int_nonneg(row.get(k)) for k in ("high","max")))
def analyze(rows):
    if len(rows)<3 or rows[0].get("kind")!="header" or rows[-1].get("kind")!="footer":
        raise ValueError("incomplete receipt")
    h,f=rows[0],rows[-1]
    units=h["units"]
    if h.get("version")!=1 or h["duration_s"]!=DURATION or h["interval_s"]!=INTERVAL or len(units)!=6 or len(set(units))!=6:
        raise ValueError("unexpected manifest")
    for u in units: unit_spec(u)
    problems=[]
    data=rows[1:-1]
    if not int_nonneg(h["start"]) or not int_nonneg(f["end"]):
        raise ValueError("invalid time")
    if f["boot"]!=h["boot"] or f["end"]-h["start"]<DURATION*10**9:
        problems.append("boot or duration mismatch")
    if [r.get("slot") for r in data]!=list(range(MAX_ROWS)):
        problems.append("missing/duplicate slots")
    summaries={u:{"rows":0,"sampled_max":None,"lifetime_peak_max":None,"max_anon":None,"max_file":None,"max_shmem":None,"identity_changes":0,"limit_changes":0,"counter_resets":0,"event_increases":{k:0 for k in EVENTS}} for u in units}
    previous={}
    previous_end=None
    min_available=None
    concurrent_sampled_sum_max=None
    for r in data:
        if r.get("kind")!="sample" or set(r.get("units",{}))!=set(units):
            raise ValueError("bad sample shape")
        t,e=r["time"],r["end"]
        if not int_nonneg(t) or not int_nonneg(e) or not int_nonneg(r["slot"]):
            raise ValueError("invalid sample clock")
        if (e<t or e-t>30*10**9 or t<h["start"] or t-h["start"]-r["slot"]*INTERVAL*10**9 not in range(0,5*10**9+1)
            or (previous_end is not None and t<previous_end) or e>f["end"]):
            problems.append("timing gap/slow/overlapping sample")
        previous_end=e
        if r.get("overlap") is not False:
            problems.append("overlapping or unknown cgroup scopes")
        hostrow=r.get("host",{})
        if (not int_nonneg(hostrow.get("mem_available")) or not int_nonneg(hostrow.get("mem_total"))
            or hostrow.get("mem_available",0)>hostrow.get("mem_total",0)
            or not all(int_nonneg(hostrow.get("psi",{}).get(k)) for k in ("some","full"))):
            problems.append("missing host counters")
        else:
            v=hostrow["mem_available"]
            min_available=v if min_available is None else min(min_available,v)
        valid=[]
        for u,row in r["units"].items():
            s=summaries[u]
            if not check_row(row):
                problems.append("missing/malformed unit sample")
                previous.pop(u,None)
                continue
            valid.append(row["current"])
            s["rows"]+=1
            for k,v in (("sampled_max",row["current"]),("lifetime_peak_max",row["peak"]),
                        ("max_anon",row["stat"]["anon"]),("max_file",row["stat"]["file"]),("max_shmem",row["stat"]["shmem"])):
                if v is not None: s[k]=max(v,s[k]) if s[k] is not None else v
            if u in previous:
                old=previous[u]
                if old["id"]!=row["id"]:
                    s["identity_changes"]+=1
                    problems.append("unit identity changed")
                else:
                    if (old["high"],old["max"])!=(row["high"],row["max"]):
                        s["limit_changes"]+=1
                        problems.append("unit limits changed")
                    for k in EVENTS:
                        delta=row["events"][k]-old["events"][k]
                        if delta<0:
                            s["counter_resets"]+=1
                            problems.append("counter reset")
                        else: s["event_increases"][k]+=delta
                    if any(row["psi"][k]<old["psi"][k] for k in ("some","full")):
                        problems.append("PSI counter reset")
            previous[u]=row
        if len(valid)==len(units) and r.get("overlap") is False:
            v=sum(valid)
            concurrent_sampled_sum_max=v if concurrent_sampled_sum_max is None else max(concurrent_sampled_sum_max,v)
    return {"coverage_complete":not problems,"problems":sorted(set(problems)),"units":summaries,
            "host_min_available":min_available,"concurrent_sampled_charge_sum_max":concurrent_sampled_sum_max,
            "fence_values":None,"requires_operator_workload_coverage_and_owner_decision":True,
            "caution":"Sampled charge, not physical GPU memory or true daily peak; lifetime peak may predate run; external workers may be uncovered."}
def unique_pairs(pairs):
    d={}
    for k,v in pairs:
        if k in d: raise ValueError("duplicate JSON key")
        d[k]=v
    return d
def invalid_constant(value):
    raise ValueError("non-finite JSON")
def main(argv=None):
    p=argparse.ArgumentParser()
    sp=p.add_subparsers(dest="cmd",required=True)
    collect=sp.add_parser("collect")
    collect.add_argument("units",nargs=6)
    review=sp.add_parser("review")
    review.add_argument("receipt",type=Path)
    a=p.parse_args(argv)
    try:
        if a.cmd=="collect":
            units=[unit_spec(s) for s in a.units]
            if len(set(units))!=6: raise ValueError("duplicate unit")
            sample(units,lambda row:print(json.dumps(row,separators=(",",":"),allow_nan=False),flush=True))
        else:
            with a.receipt.open("rb") as f:
                raw=f.read(MAX_RECEIPT+1)
            if len(raw)>MAX_RECEIPT: raise ValueError("oversized receipt")
            rows=[json.loads(line,object_pairs_hook=unique_pairs,parse_constant=invalid_constant) for line in raw.splitlines()]
            if len(rows)>MAX_ROWS+2: raise ValueError("too many rows")
            result=analyze(rows)
            result["receipt_sha256"]=hashlib.sha256(raw).hexdigest()
            print(json.dumps(result,indent=2,allow_nan=False))
            return 0 if result["coverage_complete"] else 2
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as e:
        print("receipt rejected: "+type(e).__name__,file=sys.stderr)
        return 2
    return 0
if __name__=="__main__":
    sys.exit(main())
