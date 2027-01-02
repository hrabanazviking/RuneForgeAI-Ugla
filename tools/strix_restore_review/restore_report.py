#!/usr/bin/env python3
"""Offline, read-only K2/K3 workqueue trace report (Python stdlib)."""
import argparse
from decimal import Decimal
import hashlib
import json
import re
import sys
from pathlib import Path

GIB = 1024 ** 3
MAX_BYTES = 64 * 1024 ** 2
F = "svm_range_restore_work"
LINE = re.compile(r"^.+?\s+\[(\d+)\]\s+\S+\s+(\d+\.\d+):\s+workqueue_execute_start:\s+work struct \S+: function ([^\s\[\]]+)(?:\s+\[([A-Za-z0-9_.-]+)\])?\s*$")
HEADER = re.compile(r"entries-in-buffer/entries-written:\s*(\d+)/(\d+)")
HASH = re.compile(r"[0-9a-f]{64}\Z")

def require(p, why):
    if not p:
        raise ValueError(why)

def integer(x, what):
    require(type(x) is int and x >= 0, "invalid " + what)
    return x

def digest(x):
    require(isinstance(x, str) and HASH.fullmatch(x), "invalid SHA-256")
    return x

def read(p):
    with Path(p).open("rb") as f:
        b = f.read(MAX_BYTES + 1)
    require(len(b) <= MAX_BYTES, "input exceeds offline size cap")
    return b

def load_obj(p):
    def pairs(seq):
        d = {}
        for k, v in seq:
            require(k not in d, "duplicate JSON key")
            d[k] = v
        return d
    return json.loads(read(p), object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite JSON")))

def parse_trace(raw, receipt):
    require(hashlib.sha256(raw).hexdigest() == digest(receipt["trace_sha256"]), "trace hash mismatch")
    require(raw.endswith(b"\n"), "incomplete trace line")
    header = None
    times = []
    n = 0
    cpulast = {}
    for line in raw.decode("utf-8", "strict").splitlines():
        if line.startswith("#"):
            if m := HEADER.search(line):
                require(header is None, "duplicate trace header")
                header = (int(m[1]), int(m[2]))
            continue
        if not line.strip():
            continue
        m = LINE.fullmatch(line.strip())
        require(m is not None, "unexpected trace row; require unedited workqueue_execute_start snapshot")
        cpu = int(m[1])
        ts = Decimal(m[2]) * 10 ** 9
        require(ts == ts.to_integral_value(), "timestamp finer than ns")
        t = int(ts)
        require(t >= cpulast.get(cpu, 0), "per-CPU time moved backward")
        cpulast[cpu] = t
        n += 1
        if m[3] == F:
            require(m[4] in (None, "amdgpu"), "restore symbol has unexpected module")
            times.append(t)
        elif m[3].startswith(F):
            raise ValueError("unexpected restore symbol variant; prove equivalent source before adapting")
    require(header == (n, n), "missing or inconsistent trace entries/overwrite")
    require(integer(receipt["lost_events"], "loss") == 0 and
            integer(receipt["overruns"], "overrun") == 0 and
            integer(receipt["dropped_events"], "drop") == 0,
            "trace loss; no rates")
    return times

def arm(p, trace):
    r = load_obj(p)
    require(type(r["schema"]) is int and r["schema"] in (1, 2) and r["scope"] == "host-wide-workqueue-entry" and
            r["clock"] == "boot", "unknown scope/clock/schema")
    require(r["admission_id"] and r["owner_not_using"] is True and
            r["one_battery"] is True and r["complete"] is True and
            r["stop_reason"] == "completed" and r["driver_symptoms"] is False and
            r["pressure_stop"] is False and r["telemetry_complete"] is True,
            "unadmitted, interrupted or unhealthy run")
    require(r["collector_confirmed"] is True and r["all_cpus"] is True and
            r["no_trace_gaps"] is True and r["fence_verified"] is True,
            "missing trace coverage or fence evidence")
    cap = integer(r["fence_bytes"], "fence")
    peak = integer(r["peak_cgroup_bytes"], "peak")
    require(0 < cap <= 40 * GIB and peak <= cap, "fence/peak out of envelope")
    require(integer(r["gtt_bytes"], "GTT") >= 80 * GIB, "GTT floor")
    for k in ("workload_sha256", "model_sha256", "runner_sha256", "environment_except_factor_sha256",
              "runtime_sha256", "scope_settings_sha256"):
        digest(r[k])
    require(isinstance(r["kernel_build"], str) and r["kernel_build"], "missing exact kernel build")
    require(r["factor"] in (("baseline", "pinned65536", "coarser") if r["schema"] == 1 else ("baseline", "pinned65536", "pinned1", "coarser")), "unknown factor")
    require(r["granularity_scope"] in ("unchanged", "process-local-proven"), "global granularity change forbidden")
    if r["factor"] == "coarser":
        require(r["granularity_scope"] == "process-local-proven", "hold coarser until process-local proof")
        digest(r["granularity_receipt_sha256"])
    else:
        require(r["granularity_scope"] == "unchanged", "unexpected granularity change")
    expected_env = {"pinned65536": "65536", "pinned1": "1"}.get(r["factor"])
    require(r["pinned_env"] == expected_env, "wrong env for factor")
    if expected_env is not None:
        require(r["env_before_hip_init"] is True, "environment not established before HIP initialization")
    require(r["effective_env_semantics"] in ("unknown", "runtime-source-confirmed"), "unknown evidence class")
    if r["effective_env_semantics"] == "runtime-source-confirmed":
        digest(r["runtime_semantics_receipt_sha256"])
    if r["schema"] == 2:
        require(r["effective_env_semantics"] == "runtime-source-confirmed", "schema 2 requires runtime semantics receipt")
    gran = integer(r["granularity_log2_pages"], "granularity")
    require(gran <= 63, "invalid granularity")
    start, end = [integer(r[k], k) for k in ("start_ns", "end_ns")]
    require(0 < end-start <= 1800*10**9, "duration out of envelope")
    require(integer(r["trace_start_ns"], "trace start") <= start and
            integer(r["trace_end_ns"], "trace end") >= end, "trace does not cover battery")
    t = parse_trace(read(trace), r)
    require(all(r["trace_start_ns"] <= x <= r["trace_end_ns"] for x in t), "restore outside trace receipt")
    resolution = integer(r["timestamp_resolution_ns"], "timestamp resolution")
    require(0 < resolution <= 1_000_000, "unsupported timestamp resolution")
    phases = r["phases"]
    require([x["name"] for x in phases] == ["load", "prefill", "decode"], "phase schema")
    cursor = start
    results = {}
    for phase in phases:
        a, b, tokens = [integer(phase[k], k) for k in ("start_ns", "end_ns", "tokens")]
        require(a == cursor and a < b <= end, "incomplete/overlapping phase")
        require((tokens == 0) if phase["name"] == "load" else tokens > 0, "missing real phase token count")
        require(all(abs(x-a) >= resolution and abs(x-b) >= resolution for x in t),
                "restore near quantized phase boundary; ambiguous count")
        count = sum(a <= x < b for x in t)
        results[phase["name"]] = {"entries": count, "seconds": (b-a)/1e9,
                "actual_tokens": tokens, "entries_per_second": count*1e9/(b-a),
                "entries_per_token": count/tokens if tokens else None}
        cursor = b
    require(cursor == end, "phase coverage")
    return r, results

def compare(a, b):
    ar, av = a
    br, bv = b
    require(ar["factor"] == "baseline" and br["factor"] in ("pinned65536", "pinned1", "coarser"), "need baseline and one variant")
    for k in ("workload_sha256", "model_sha256", "runner_sha256", "environment_except_factor_sha256",
              "runtime_sha256", "scope_settings_sha256", "kernel_build", "gtt_bytes", "fence_bytes", "scope"):
        require(ar[k] == br[k], "unmatched " + k)
    require(ar["schema"] == br["schema"], "unmatched receipt schema")
    if ar["schema"] == 2:
        require(ar["runtime_semantics_receipt_sha256"] == br["runtime_semantics_receipt_sha256"], "unmatched runtime semantics receipt")
    require(ar["admission_id"] != br["admission_id"], "duplicate admission")
    if br["factor"] == "coarser":
        require(br["granularity_log2_pages"] > ar["granularity_log2_pages"], "not coarser")
    else:
        require(br["granularity_log2_pages"] == ar["granularity_log2_pages"], "changed more than one factor")
    for k in av:
        require(av[k]["actual_tokens"] == bv[k]["actual_tokens"], "unmatched actual tokens")
    return {"scope": ar["scope"], "caution": "Host-wide callback starts including early returns; not per-process, ranges, pages, successful restores or causal proof.",
            "env_semantics": br["effective_env_semantics"], "factor": br["factor"],
            "baseline": av, "variant": bv,
            "delta_per_second": {k: bv[k]["entries_per_second"]-av[k]["entries_per_second"] for k in av},
            "delta_per_token": {k: (bv[k]["entries_per_token"]-av[k]["entries_per_token"]) if av[k]["entries_per_token"] is not None else None for k in av}}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline_receipt")
    p.add_argument("baseline_trace")
    p.add_argument("variant_receipt")
    p.add_argument("variant_trace")
    args = p.parse_args()
    try:
        result = compare(arm(args.baseline_receipt, args.baseline_trace), arm(args.variant_receipt, args.variant_trace))
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError) as e:
        print("INVALID: " + str(e), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0

if __name__ == "__main__":
    sys.exit(main())
