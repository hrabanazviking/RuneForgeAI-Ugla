"""End-to-end offline proof: receipts built by make_restore_receipt from
synthetic collector output are accepted by Saga's analyzer UNMODIFIED
(tools/strix_restore_review/restore_report.py), and the same pair with one
loss counter forced nonzero is rejected. No live trace exists anywhere in
this test; every input is fabricated in a temp directory."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ANALYZER = HERE.parent / "strix_restore_review" / "restore_report.py"
RECEIPT_TOOL = HERE / "make_restore_receipt.py"
RESTORE = "svm_range_restore_work"
G = 1024 ** 3
SEMANTICS = ("GPU_PINNED_MIN_XFER_SIZE is denominated in MiB in the measured "
             "runtime build (RocSettings constructor shifts the stored value "
             "<<20 before use); compiled-in default 128 MiB. Proven from the "
             "installed libamdhip64.so.7 of that build; no claim is made "
             "about any other build.\n")
BASE_EVENTS = [(0, "1.100000", RESTORE), (1, "2.100000", RESTORE),
               (0, "3.100000", RESTORE), (1, "3.300000", RESTORE)]
VARIANT_EVENTS = [(0, "1.100000", RESTORE), (1, "2.100000", RESTORE),
                  (0, "3.100000", RESTORE)]

def make_trace(events):
    rows = []
    for i, (cpu, ts, fn) in enumerate(events):
        suffix = " [amdgpu]" if fn == RESTORE else ""
        rows.append(" kworker-%d [%03d] d..2 %s: workqueue_execute_start: "
                    "work struct %04x: function %s%s"
                    % (cpu + 1, cpu, ts, 0x1000 + i, fn, suffix))
    header = ("# tracer: nop\n# entries-in-buffer/entries-written: %d/%d   #P:2\n"
              % (len(rows), len(rows)))
    return header + "\n".join(rows) + "\n"

def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)

@unittest.skipUnless(ANALYZER.exists(), "Saga's analyzer not present in this tree")
class TestOfflineProof(unittest.TestCase):
    def build_pair(self, td, schema=1, variant_factor="pinned65536"):
        td = Path(td)
        inputs = {}
        for k in ("workload", "model", "runner", "environment_except_factor",
                  "runtime", "scope_settings"):
            f = td / ("shared-" + k + ".bin")
            f.write_bytes(("shared-content-" + k).encode())
            inputs[k] = [str(f)]
        (td / "cg").mkdir()
        (td / "cg" / "memory.peak").write_text(str(30 * G) + "\n")
        phases = {"phases": [
            {"name": "load", "start_ns": 10**9, "end_ns": 2 * 10**9, "tokens": 0},
            {"name": "prefill", "start_ns": 2 * 10**9, "end_ns": 3 * 10**9, "tokens": 10},
            {"name": "decode", "start_ns": 3 * 10**9, "end_ns": 4 * 10**9, "tokens": 2}]}
        (td / "phases.json").write_text(json.dumps(phases))
        arms = {}
        for label, admission, factor, events in (
                ("baseline", "proof-base", "baseline", BASE_EVENTS),
                ("variant", "proof-variant", variant_factor, VARIANT_EVENTS)):
            trace_text = make_trace(events)
            trace_path = td / (label + ".trace")
            trace_path.write_text(trace_text)
            stats = {"clock": "boot",
                     "trace_sha256": hashlib.sha256(trace_text.encode()).hexdigest(),
                     "trace_start_ns": 10**9, "trace_end_ns": 4 * 10**9,
                     "lost_events": 0, "overruns": 0, "dropped_events": 0,
                     "timestamp_resolution_ns": 1000}
            stats_path = td / (label + ".stats.json")
            stats_path.write_text(json.dumps(stats))
            manifest = {
                "admission_id": admission, "factor": factor, "schema": schema,
                "pinned_env": {"pinned65536":"65536","pinned1":"1"}.get(factor),
                "granularity_log2_pages": 9, "kernel_build": "synthetic-kernel",
                "gtt_bytes": 80 * G, "fence_bytes": 40 * G,
                "fence_cgroup": str(td / "cg"), "hash_inputs": inputs,
                "env_semantics_text": SEMANTICS,
                "attestations": {"owner_not_using": True, "one_battery": True,
                                 "fence_verified": True, "telemetry_complete": True,
                                 "collector_confirmed": True, "all_cpus": True,
                                 "driver_symptoms": False, "pressure_stop": False}}
            if factor in ("pinned65536","pinned1"):
                manifest["env_before_hip_init"] = True
            manifest_path = td / (label + ".manifest.json")
            manifest_path.write_text(json.dumps(manifest))
            receipt_path = td / (label + ".receipt.json")
            p = run([sys.executable, str(RECEIPT_TOOL), "--manifest", str(manifest_path),
                     "--phases", str(td / "phases.json"),
                     "--collector-stats", str(stats_path), "--out", str(receipt_path)])
            self.assertEqual(p.returncode, 0, p.stderr)
            arms[label] = (str(receipt_path), str(trace_path))
        return arms
    def analyze(self, arms):
        return run([sys.executable, str(ANALYZER), arms["baseline"][0], arms["baseline"][1],
                    arms["variant"][0], arms["variant"][1]])
    def test_valid_pair_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            p = self.analyze(self.build_pair(td))
            self.assertEqual(p.returncode, 0, p.stderr)
            r = json.loads(p.stdout)
            self.assertEqual(r["baseline"]["decode"]["entries_per_token"], 1.0)
            self.assertEqual(r["variant"]["decode"]["entries_per_token"], 0.5)
            self.assertIsNone(r["baseline"]["load"]["entries_per_token"])
            self.assertEqual(r["env_semantics"], "runtime-source-confirmed")
            self.assertEqual(r["factor"], "pinned65536")
    def test_schema2_pinned1_pair(self):
        with tempfile.TemporaryDirectory() as td:
            p=self.analyze(self.build_pair(td,2,"pinned1"))
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertEqual(json.loads(p.stdout)["factor"],"pinned1")
    def test_loss_counter_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            arms = self.build_pair(td)
            receipt = json.loads(Path(arms["variant"][0]).read_text())
            receipt["lost_events"] = 1
            Path(arms["variant"][0]).write_text(json.dumps(receipt))
            p = self.analyze(arms)
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertEqual(p.stdout, "")
            self.assertIn("trace loss", p.stderr)

if __name__ == "__main__":
    unittest.main()
