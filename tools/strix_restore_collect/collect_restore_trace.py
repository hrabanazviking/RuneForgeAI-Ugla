#!/usr/bin/env python3
"""K2 restore-trace collector: isolated ftrace instance, boot clock, one event.

Drives ONLY an instance directory under <tracing-root>/instances/: never the
root tracing instance, any other event, or any kernel parameter. The single
enabled event is workqueue:workqueue_execute_start, whose rows carry the
svm_range_restore_work [amdgpu] callback starts the offline analyzer counts
(tools/strix_restore_review/restore_report.py). Fail-closed: at stop, per-CPU
buffer stats are read before the snapshot is copied out; if any overrun or
dropped-events counter is nonzero, NO snapshot is emitted and the exit code
is nonzero. A lossy trace is evidence of a failed run, never a measurement.
Stdlib only. Live use is gated on the admitted K2 run (see README.md). The
tracing root is overridable (--root / STRIX_TRACING_ROOT) so the whole state
machine can be exercised offline against a synthetic tracefs tree.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_ROOT = "/sys/kernel/tracing"
EVENT_ENABLE = Path("events/workqueue/workqueue_execute_start/enable")
NAME = re.compile(r"[A-Za-z0-9_-]+\Z")
RESOLUTION_NS = 1000  # ftrace text timestamps carry microsecond resolution

class CollectError(Exception):
    pass

def boot_now_ns():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)

def _put(path, value):
    path.write_text(str(value) + "\n")

def instance_dir(root, name):
    if not NAME.fullmatch(name or ""):
        raise CollectError("invalid instance name: %r" % (name,))
    base = Path(root) / "instances"
    inst = base / name
    if inst.resolve().parent != base.resolve():
        raise CollectError("instance path escapes the instances directory")
    return inst

def cpu_dirs(inst):
    per_cpu = inst / "per_cpu"
    if not per_cpu.is_dir():
        return []
    return sorted(p for p in per_cpu.iterdir() if p.is_dir())

def configure_instance(inst, per_cpu_kb):
    """Boot clock, generous buffers, nop tracer, exactly one event enabled."""
    if not inst.is_dir():
        raise CollectError("tracing instance does not exist: %s" % inst)
    if not (inst / EVENT_ENABLE).exists():
        raise CollectError("workqueue_execute_start event unavailable under %s" % inst)
    cpus = cpu_dirs(inst)
    n = len(cpus) if cpus else (os.cpu_count() or 1)
    _put(inst / "trace_clock", "boot")
    if (inst / "current_tracer").exists():
        _put(inst / "current_tracer", "nop")
    if (inst / "buffer_size_kb").exists():
        _put(inst / "buffer_size_kb", per_cpu_kb * n)
    for cpu in cpus:
        knob = cpu / "buffer_size_kb"
        if knob.exists():
            _put(knob, per_cpu_kb)
    if (inst / "events" / "enable").exists():
        _put(inst / "events" / "enable", 0)  # nothing else may ride along
    _put(inst / EVENT_ENABLE, 1)

def read_stats(inst):
    """Per-CPU buffer stats; the overrun/dropped sums are the loss proof."""
    per_cpu = {}
    totals = {"entries": 0, "overrun": 0, "dropped_events": 0}
    for cpu in cpu_dirs(inst):
        stats_file = cpu / "stats"
        if not stats_file.exists():
            raise CollectError("missing buffer stats: %s" % stats_file)
        got = {"entries": 0, "overrun": 0, "dropped_events": 0}
        for line in stats_file.read_text().splitlines():
            key, _, val = line.partition(":")
            key = key.strip()
            if key == "dropped events":
                key = "dropped_events"
            if key in got:
                got[key] = int(val.strip())
        per_cpu[cpu.name] = got
        for k in totals:
            totals[k] += got[k]
    if not per_cpu:
        raise CollectError("no per-CPU buffers found under %s" % inst)
    return per_cpu, totals

def start_collection(root, name, per_cpu_kb):
    inst = instance_dir(root, name)
    if inst.exists():
        raise CollectError("instance %s already exists; stop it first" % name)
    inst.mkdir(parents=True)
    try:
        configure_instance(inst, per_cpu_kb)
    except Exception:
        try:
            inst.rmdir()  # a real half-made instance removes cleanly
        except OSError:
            pass
        raise
    _put(inst / "tracing_on", 1)
    return {"instance": name, "root": str(root), "trace_start_ns": boot_now_ns()}

def finish_collection(inst, out_path):
    """Stop tracing; verify zero loss; copy the raw trace out verbatim.
    Returns the collector stats sidecar. On any loss, raises CollectError and
    writes nothing: the snapshot is refused, not merely flagged."""
    _put(inst / "tracing_on", 0)
    end_ns = boot_now_ns()
    per_cpu, totals = read_stats(inst)
    lost = totals["overrun"] + totals["dropped_events"]
    sidecar = {"clock": "boot", "instance": inst.name, "trace_end_ns": end_ns,
               "lost_events": lost, "overruns": totals["overrun"],
               "dropped_events": totals["dropped_events"], "entries": totals["entries"],
               "timestamp_resolution_ns": RESOLUTION_NS, "per_cpu": per_cpu}
    if lost:
        raise CollectError("trace loss: overrun=%d dropped_events=%d; snapshot refused"
                           % (totals["overrun"], totals["dropped_events"]))
    raw = (inst / "trace").read_bytes()
    Path(out_path).write_bytes(raw)
    sidecar["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    return sidecar

def _write_sidecar(path, sidecar, state):
    sidecar["trace_start_ns"] = state["trace_start_ns"]
    Path(path).write_text(json.dumps(sidecar, indent=2) + "\n")

def _remove_instance(inst):
    try:
        inst.rmdir()
    except OSError:
        pass  # synthetic trees keep their files; a real instance dir is empty

def cmd_start(args):
    state = start_collection(args.root, args.instance, args.per_cpu_kb)
    Path(args.state).write_text(json.dumps(state, indent=2) + "\n")
    print("collecting in instance %s (boot clock, one event)" % args.instance)
    return 0

def cmd_stop(args):
    state = json.loads(Path(args.state).read_text())
    inst = instance_dir(state["root"], state["instance"])
    sidecar = finish_collection(inst, args.out)
    _write_sidecar(args.stats_out or (args.out + ".stats.json"), sidecar, state)
    _remove_instance(inst)
    Path(args.state).unlink()
    print("snapshot written: %s (sha256 %s)" % (args.out, sidecar["trace_sha256"]))
    return 0

def cmd_run(args):
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise CollectError("run: no command given after --")
    state = start_collection(args.root, args.instance, args.per_cpu_kb)
    inst = instance_dir(args.root, args.instance)
    try:
        rc = subprocess.run(command).returncode
    finally:
        try:
            sidecar = finish_collection(inst, args.out)
        except CollectError:
            _remove_instance(inst)
            raise
        _write_sidecar(args.stats_out or (args.out + ".stats.json"), sidecar, state)
        _remove_instance(inst)
    return rc

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=os.environ.get("STRIX_TRACING_ROOT", DEFAULT_ROOT),
                   help="tracing root (default %(default)s)")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("start", "stop", "run"):
        q = sub.add_parser(name)
        q.add_argument("--instance", default="strix_restore")
        q.add_argument("--per-cpu-kb", type=int, default=16384)
        if name != "run":
            q.add_argument("--state", required=True)
        if name != "start":
            q.add_argument("--out", required=True)
            q.add_argument("--stats-out")
        if name == "run":
            q.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    try:
        return {"start": cmd_start, "stop": cmd_stop, "run": cmd_run}[args.cmd](args)
    except CollectError as e:
        print("REFUSED: " + str(e), file=sys.stderr)
        return 3
    except OSError as e:
        print("ERROR: " + str(e), file=sys.stderr)
        return 3

if __name__ == "__main__":
    sys.exit(main())
