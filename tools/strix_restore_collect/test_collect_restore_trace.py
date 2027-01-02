import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_restore_trace as C

TRACE_BYTES = (b"# tracer: nop\n"
               b"# entries-in-buffer/entries-written: 2/2   #P:2\n"
               b" kworker-1 [000] d..2 1.100000: workqueue_execute_start: "
               b"work struct 0001: function svm_range_restore_work [amdgpu]\n")

def make_instance(root, name="inst", overrun=0, dropped=0):
    inst = Path(root) / "instances" / name
    (inst / "events" / "workqueue" / "workqueue_execute_start").mkdir(parents=True)
    (inst / "per_cpu" / "cpu0").mkdir(parents=True)
    (inst / "per_cpu" / "cpu1").mkdir(parents=True)
    files = {
        "trace_clock": "local global counter [boot]\n",
        "current_tracer": "nop\n",
        "buffer_size_kb": "1024\n",
        "tracing_on": "0\n",
        "events/enable": "0\n",
        "events/workqueue/workqueue_execute_start/enable": "0\n",
        "per_cpu/cpu0/buffer_size_kb": "512\n",
        "per_cpu/cpu1/buffer_size_kb": "512\n",
        "per_cpu/cpu0/stats": "entries: 2\noverrun: 0\ncommit overrun: 0\ndropped events: 0\n",
        "per_cpu/cpu1/stats": "entries: 1\noverrun: %d\ncommit overrun: 0\ndropped events: %d\n" % (overrun, dropped),
    }
    for rel, text in files.items():
        (inst / rel).write_text(text)
    (inst / "trace").write_bytes(TRACE_BYTES)
    return inst

class TestCollector(unittest.TestCase):
    def test_configure(self):
        with tempfile.TemporaryDirectory() as td:
            inst = make_instance(td)
            C.configure_instance(inst, 2048)
            self.assertEqual((inst / "trace_clock").read_text(), "boot\n")
            self.assertEqual((inst / "current_tracer").read_text(), "nop\n")
            self.assertEqual((inst / "buffer_size_kb").read_text(), "4096\n")
            self.assertEqual((inst / "per_cpu" / "cpu1" / "buffer_size_kb").read_text(), "2048\n")
            self.assertEqual((inst / "events" / "enable").read_text(), "0\n")
            self.assertEqual((inst / C.EVENT_ENABLE).read_text(), "1\n")
    def test_configure_missing_event(self):
        with tempfile.TemporaryDirectory() as td:
            inst = Path(td) / "instances" / "bare"
            inst.mkdir(parents=True)
            with self.assertRaises(C.CollectError):
                C.configure_instance(inst, 1024)
    def test_read_stats_sums(self):
        with tempfile.TemporaryDirectory() as td:
            inst = make_instance(td, overrun=2, dropped=3)
            per_cpu, totals = C.read_stats(inst)
            self.assertEqual(totals, {"entries": 3, "overrun": 2, "dropped_events": 3})
            self.assertEqual(per_cpu["cpu0"]["entries"], 2)
    def test_finish_ok(self):
        with tempfile.TemporaryDirectory() as td:
            inst = make_instance(td)
            C.configure_instance(inst, 1024)
            out = Path(td) / "snap.trace"
            sidecar = C.finish_collection(inst, out)
            self.assertEqual(out.read_bytes(), TRACE_BYTES)
            self.assertEqual(sidecar["trace_sha256"], hashlib.sha256(TRACE_BYTES).hexdigest())
            self.assertEqual(sidecar["lost_events"], 0)
            self.assertEqual(sidecar["entries"], 3)
            self.assertEqual(sidecar["timestamp_resolution_ns"], 1000)
            self.assertEqual((inst / "tracing_on").read_text(), "0\n")
    def test_finish_loss_refused(self):
        for kw in ({"overrun": 1}, {"dropped": 1}):
            with self.subTest(**kw), tempfile.TemporaryDirectory() as td:
                inst = make_instance(td, **kw)
                out = Path(td) / "snap.trace"
                with self.assertRaises(C.CollectError):
                    C.finish_collection(inst, out)
                self.assertFalse(out.exists())  # refused, not flagged
    def test_instance_name_validation(self):
        for bad in ("../x", "a/b", "", "..", "a b", "a.b"):
            with self.subTest(bad=bad), self.assertRaises(C.CollectError):
                C.instance_dir("/nonexistent-root", bad)
        ok = C.instance_dir("/nonexistent-root", "ok-name_1")
        self.assertEqual(ok.name, "ok-name_1")
    def test_start_refuses_existing_instance(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "instances" / "inst").mkdir(parents=True)
            with self.assertRaises(C.CollectError):
                C.start_collection(td, "inst", 1024)

if __name__ == "__main__":
    unittest.main()
