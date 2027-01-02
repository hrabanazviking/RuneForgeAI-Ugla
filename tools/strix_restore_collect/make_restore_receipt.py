#!/usr/bin/env python3
"""Assemble a K2/K3 restore-measurement receipt in Saga's pinned shape.

The field shape is governed by tools/strix_restore_review/restore_report.py
(arm) and the receipt() helper in its test file; this tool emits exactly
those fields and nothing the analyzer would reject on shape. The six content
hashes are computed here from the actual files the manifest names. Run
attestations (owner not using, fence verified, ...) are operator-supplied
manifest values, never invented here; the loss fields and no_trace_gaps are
derived from the collector's stats sidecar, never attested. Fail-closed: a
completed receipt is refused over a lossy trace, a missing attestation, or
an out-of-envelope fence/peak; a failed run may still be emitted as evidence
with complete=false, which the analyzer rejects as an arm, as it should.

Env semantics: the receipt carries the analyzer's evidence class
("unknown" / "runtime-source-confirmed"). A manifest-supplied semantics
statement (e.g. the GPU_PINNED_MIN_XFER_SIZE units finding for one measured
runtime build) is written verbatim to a semantics-receipt file and its
SHA-256 is carried as runtime_semantics_receipt_sha256; the descriptive
text itself never enters the enum field, and no claim is made about builds
the statement does not name. Stdlib only; no live action of any kind.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

GIB = 1024 ** 3
HASH_KEYS = ("workload", "model", "runner", "environment_except_factor",
             "runtime", "scope_settings")
PHASE_NAMES = ["load", "prefill", "decode"]
ATTEST_KEYS = ("owner_not_using", "one_battery", "fence_verified",
               "telemetry_complete", "collector_confirmed", "all_cpus",
               "driver_symptoms", "pressure_stop")

class ReceiptError(Exception):
    pass

def sha256_files(paths):
    h = hashlib.sha256()
    for p in paths:
        with Path(p).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()

def load_json(path):
    return json.loads(Path(path).read_text())

def build_receipt(manifest, phases_doc, stats, semantics_out=None):
    hi = manifest.get("hash_inputs") or {}
    missing = [k for k in HASH_KEYS if not hi.get(k)]
    if missing:
        raise ReceiptError("manifest hash_inputs missing: " + ", ".join(missing))
    hashes = {k + "_sha256": sha256_files(hi[k]) for k in HASH_KEYS}
    plist = phases_doc["phases"] if isinstance(phases_doc, dict) else phases_doc
    if [p["name"] for p in plist] != PHASE_NAMES:
        raise ReceiptError("phases must be exactly load/prefill/decode, in order")
    phases = [{"name": p["name"], "start_ns": int(p["start_ns"]),
               "end_ns": int(p["end_ns"]), "tokens": int(p["tokens"])} for p in plist]
    if "peak_cgroup_bytes" in manifest:
        peak = int(manifest["peak_cgroup_bytes"])
    elif manifest.get("fence_cgroup"):
        peak = int(Path(manifest["fence_cgroup"], "memory.peak").read_text().strip())
    else:
        raise ReceiptError("manifest names neither peak_cgroup_bytes nor fence_cgroup")
    att = manifest.get("attestations") or {}
    missing = [k for k in ATTEST_KEYS if k not in att]
    if missing:
        raise ReceiptError("manifest attestations missing: " + ", ".join(missing))
    if stats.get("clock", "boot") != "boot":
        raise ReceiptError("collector stats clock is not the boot clock")
    lost = int(stats["lost_events"]); over = int(stats["overruns"]); drop = int(stats["dropped_events"])
    no_gaps = lost == 0 and over == 0 and drop == 0
    complete = bool(manifest.get("complete", True))
    stop_reason = manifest.get("stop_reason", "completed")
    if not no_gaps:
        if complete:
            raise ReceiptError("collector recorded trace loss (lost=%d overruns=%d "
                               "dropped=%d); refusing a completed receipt over a "
                               "lossy trace" % (lost, over, drop))
        if stop_reason == "completed":
            stop_reason = "trace-loss"
    fence = int(manifest["fence_bytes"])
    if complete and not (0 < fence <= 40 * GIB and peak <= fence):
        raise ReceiptError("fence/peak outside the admitted envelope for a completed run")
    factor = manifest["factor"]
    schema = manifest.get("schema", 1)
    if type(schema) is not int or schema not in (1, 2):
        raise ReceiptError("unknown receipt schema")
    allowed = ("baseline", "pinned65536", "coarser") if schema == 1 else ("baseline", "pinned65536", "pinned1", "coarser")
    if factor not in allowed:
        raise ReceiptError("unknown factor for receipt schema")
    expected_env = {"pinned65536": "65536", "pinned1": "1"}.get(factor)
    if manifest.get("pinned_env") != expected_env:
        raise ReceiptError("wrong pinned_env for factor")
    if schema == 2 and not (isinstance(manifest.get("env_semantics_text"), str) and manifest["env_semantics_text"].strip()):
        raise ReceiptError("schema 2 requires runtime semantics statement")
    r = {"schema": schema, "scope": "host-wide-workqueue-entry", "clock": "boot",
         "admission_id": manifest["admission_id"],
         "owner_not_using": bool(att["owner_not_using"]),
         "one_battery": bool(att["one_battery"]), "complete": complete,
         "stop_reason": stop_reason,
         "driver_symptoms": bool(att["driver_symptoms"]),
         "pressure_stop": bool(att["pressure_stop"]),
         "telemetry_complete": bool(att["telemetry_complete"]),
         "collector_confirmed": bool(att["collector_confirmed"]),
         "all_cpus": bool(att["all_cpus"]), "no_trace_gaps": no_gaps,
         "fence_verified": bool(att["fence_verified"]),
         "fence_bytes": fence, "peak_cgroup_bytes": peak,
         "gtt_bytes": int(manifest["gtt_bytes"]),
         "kernel_build": manifest["kernel_build"], "factor": factor,
         "pinned_env": manifest.get("pinned_env"),
         "granularity_log2_pages": int(manifest["granularity_log2_pages"]),
         "start_ns": phases[0]["start_ns"], "end_ns": phases[-1]["end_ns"],
         "trace_start_ns": int(stats["trace_start_ns"]),
         "trace_end_ns": int(stats["trace_end_ns"]),
         "trace_sha256": stats["trace_sha256"],
         "lost_events": lost, "overruns": over, "dropped_events": drop,
         "timestamp_resolution_ns": int(stats["timestamp_resolution_ns"]),
         "phases": phases}
    r.update(hashes)
    if expected_env is not None:
        if manifest.get("env_before_hip_init") is not True:
            raise ReceiptError("pinned variant requires confirmed pre-HIP environment")
        r["env_before_hip_init"] = True
    if factor == "coarser":
        if not manifest.get("granularity_receipt"):
            raise ReceiptError("coarser requires a granularity_receipt file to hash")
        r["granularity_scope"] = "process-local-proven"
        r["granularity_receipt_sha256"] = sha256_files([manifest["granularity_receipt"]])
    else:
        r["granularity_scope"] = "unchanged"
    text = manifest.get("env_semantics_text")
    if text:
        if not semantics_out:
            raise ReceiptError("env_semantics_text needs a semantics receipt output path")
        Path(semantics_out).write_text(text)
        r["effective_env_semantics"] = "runtime-source-confirmed"
        r["runtime_semantics_receipt_sha256"] = sha256_files([semantics_out])
    else:
        r["effective_env_semantics"] = "unknown"
    return r

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--phases", required=True, help="runner phase log JSON")
    p.add_argument("--collector-stats", required=True, help="collector sidecar JSON")
    p.add_argument("--out", required=True)
    p.add_argument("--semantics-out", help="default: <out>.semantics.txt")
    args = p.parse_args()
    try:
        manifest = load_json(args.manifest)
        semantics_out = args.semantics_out or (args.out + ".semantics.txt")
        r = build_receipt(manifest, load_json(args.phases),
                          load_json(args.collector_stats), semantics_out)
    except (ReceiptError, OSError, KeyError, ValueError) as e:
        print("REFUSED: " + str(e), file=sys.stderr)
        return 3
    Path(args.out).write_text(json.dumps(r, indent=2) + "\n")
    print("receipt written: %s (factor %s, no_trace_gaps %s)"
          % (args.out, r["factor"], r["no_trace_gaps"]))
    return 0

if __name__ == "__main__":
    sys.exit(main())
