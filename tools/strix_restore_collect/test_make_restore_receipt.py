import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_restore_receipt as M

G = 1024 ** 3
SEMANTICS = ("GPU_PINNED_MIN_XFER_SIZE is denominated in MiB in the measured "
             "runtime build (RocSettings constructor shifts the value <<20); "
             "compiled default 128 MiB. Synthetic fixture text.\n")

def make_inputs(td, stats_loss=0):
    td = Path(td)
    inputs = {}
    for k in M.HASH_KEYS:
        f = td / (k + ".bin")
        f.write_bytes(("content-of-" + k).encode())
        inputs[k] = [str(f)]
    (td / "cg").mkdir(exist_ok=True)
    (td / "cg" / "memory.peak").write_text(str(30 * G) + "\n")
    phases = {"phases": [
        {"name": "load", "start_ns": 10**9, "end_ns": 2 * 10**9, "tokens": 0},
        {"name": "prefill", "start_ns": 2 * 10**9, "end_ns": 3 * 10**9, "tokens": 10},
        {"name": "decode", "start_ns": 3 * 10**9, "end_ns": 4 * 10**9, "tokens": 2}]}
    stats = {"clock": "boot", "trace_sha256": "c" * 64,
             "trace_start_ns": 10**9, "trace_end_ns": 4 * 10**9,
             "lost_events": stats_loss, "overruns": stats_loss,
             "dropped_events": 0, "timestamp_resolution_ns": 1000}
    manifest = {
        "admission_id": "test-admission", "factor": "baseline", "pinned_env": None,
        "granularity_log2_pages": 9, "kernel_build": "synthetic-kernel",
        "gtt_bytes": 80 * G, "fence_bytes": 40 * G, "fence_cgroup": str(td / "cg"),
        "hash_inputs": inputs,
        "attestations": {"owner_not_using": True, "one_battery": True,
                         "fence_verified": True, "telemetry_complete": True,
                         "collector_confirmed": True, "all_cpus": True,
                         "driver_symptoms": False, "pressure_stop": False}}
    return manifest, phases, stats

class TestReceipt(unittest.TestCase):
    def test_completed_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, phases, stats = make_inputs(td)
            r = M.build_receipt(manifest, phases, stats, str(Path(td) / "sem.txt"))
            self.assertEqual(r["schema"], 1)
            self.assertEqual(r["scope"], "host-wide-workqueue-entry")
            self.assertEqual(r["clock"], "boot")
            self.assertEqual(r["peak_cgroup_bytes"], 30 * G)
            self.assertTrue(r["no_trace_gaps"])
            self.assertEqual(r["start_ns"], 10**9)
            self.assertEqual(r["end_ns"], 4 * 10**9)
            self.assertEqual(r["effective_env_semantics"], "unknown")
            self.assertNotIn("runtime_semantics_receipt_sha256", r)
            self.assertEqual(r["granularity_scope"], "unchanged")
            for k in M.HASH_KEYS:
                want = hashlib.sha256(("content-of-" + k).encode()).hexdigest()
                self.assertEqual(r[k + "_sha256"], want)
    def test_semantics_confirmed(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, phases, stats = make_inputs(td)
            manifest["env_semantics_text"] = SEMANTICS
            sem = Path(td) / "sem.txt"
            r = M.build_receipt(manifest, phases, stats, str(sem))
            self.assertEqual(sem.read_text(), SEMANTICS)
            self.assertEqual(r["effective_env_semantics"], "runtime-source-confirmed")
            self.assertEqual(r["runtime_semantics_receipt_sha256"],
                             hashlib.sha256(SEMANTICS.encode()).hexdigest())
    def test_pinned_variant(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, phases, stats = make_inputs(td)
            manifest.update(factor="pinned65536", pinned_env="65536",
                            env_before_hip_init=True)
            r = M.build_receipt(manifest, phases, stats, str(Path(td) / "sem.txt"))
            self.assertEqual(r["pinned_env"], "65536")
            self.assertTrue(r["env_before_hip_init"])
            manifest2, phases2, stats2 = make_inputs(td)
            manifest2.update(factor="pinned65536", pinned_env="65536")
            with self.assertRaises(M.ReceiptError):
                M.build_receipt(manifest2, phases2, stats2, str(Path(td) / "s2.txt"))
    def test_loss_completed_refused(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, phases, stats = make_inputs(td, stats_loss=1)
            with self.assertRaises(M.ReceiptError):
                M.build_receipt(manifest, phases, stats, str(Path(td) / "sem.txt"))
    def test_loss_failed_run_emitted_as_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, phases, stats = make_inputs(td, stats_loss=1)
            manifest["complete"] = False
            r = M.build_receipt(manifest, phases, stats, str(Path(td) / "sem.txt"))
            self.assertFalse(r["complete"])
            self.assertFalse(r["no_trace_gaps"])
            self.assertEqual(r["stop_reason"], "trace-loss")
    def test_missing_attestation_refused(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, phases, stats = make_inputs(td)
            del manifest["attestations"]["all_cpus"]
            with self.assertRaises(M.ReceiptError):
                M.build_receipt(manifest, phases, stats, str(Path(td) / "sem.txt"))
    def test_coarser_gate(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, phases, stats = make_inputs(td)
            manifest.update(factor="coarser", granularity_log2_pages=10)
            with self.assertRaises(M.ReceiptError):
                M.build_receipt(manifest, phases, stats, str(Path(td) / "sem.txt"))
            gfile = Path(td) / "gran.json"
            gfile.write_text("{\"scope\": \"process-local\"}\n")
            manifest["granularity_receipt"] = str(gfile)
            r = M.build_receipt(manifest, phases, stats, str(Path(td) / "sem.txt"))
            self.assertEqual(r["granularity_scope"], "process-local-proven")
            self.assertEqual(r["granularity_receipt_sha256"],
                             hashlib.sha256(gfile.read_bytes()).hexdigest())
    def test_cli(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, phases, stats = make_inputs(td)
            td = Path(td)
            (td / "m.json").write_text(json.dumps(manifest))
            (td / "p.json").write_text(json.dumps(phases))
            (td / "s.json").write_text(json.dumps(stats))
            out = td / "r.json"
            p = subprocess.run([sys.executable, str(HERE / "make_restore_receipt.py"),
                                "--manifest", str(td / "m.json"), "--phases", str(td / "p.json"),
                                "--collector-stats", str(td / "s.json"), "--out", str(out)],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(json.loads(out.read_text())["admission_id"], "test-admission")

    def test_schema2_pinned1(self):
        with tempfile.TemporaryDirectory() as td:
            m,p,s = make_inputs(td)
            m.update(schema=2,factor="pinned1",pinned_env="1",env_before_hip_init=True,env_semantics_text=SEMANTICS)
            r=M.build_receipt(m,p,s,str(Path(td)/"sem.txt"))
            self.assertEqual(r["schema"],2)
            self.assertEqual(r["factor"],"pinned1")
            self.assertEqual(r["pinned_env"],"1")
            for changes in ({"schema":1},{"pinned_env":"65536"},{"env_before_hip_init":False},{"env_semantics_text":None}):
                with self.assertRaises(M.ReceiptError):
                    M.build_receipt(dict(m,**changes),p,s,str(Path(td)/"sem.txt"))

if __name__ == "__main__":
    unittest.main()
