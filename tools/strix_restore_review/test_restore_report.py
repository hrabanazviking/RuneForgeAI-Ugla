import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("restore_report.py")
G = 1024**3
TRACE = """# tracer: nop
# entries-in-buffer/entries-written: 4/4   #P:2
 kworker-1 [000] d..2 1.100000: workqueue_execute_start: work struct 0001: function svm_range_restore_work [amdgpu]
 kworker-2 [001] d..2 2.100000: workqueue_execute_start: work struct 0002: function svm_range_restore_work [amdgpu]
 kworker-1 [000] d..2 3.100000: workqueue_execute_start: work struct 0001: function svm_range_restore_work [amdgpu]
 kworker-2 [001] d..2 3.300000: workqueue_execute_start: work struct 0002: function other
"""
def receipt():
    r=dict(schema=1,scope="host-wide-workqueue-entry",clock="boot",admission_id="a",owner_not_using=True,one_battery=True,complete=True,stop_reason="completed",driver_symptoms=False,pressure_stop=False,telemetry_complete=True,collector_confirmed=True,all_cpus=True,no_trace_gaps=True,fence_verified=True,fence_bytes=40*G,peak_cgroup_bytes=30*G,gtt_bytes=80*G,kernel_build="synthetic",factor="baseline",granularity_scope="unchanged",pinned_env=None,effective_env_semantics="unknown",granularity_log2_pages=9,start_ns=10**9,end_ns=4*10**9,trace_start_ns=10**9,trace_end_ns=4*10**9,lost_events=0,overruns=0,dropped_events=0,timestamp_resolution_ns=1000, phases=[dict(name=n,start_ns=i*10**9,end_ns=(i+1)*10**9,tokens=t) for i,n,t in [(1,"load",0),(2,"prefill",10),(3,"decode",2)]])
    for k in ("workload_sha256","model_sha256","runner_sha256","environment_except_factor_sha256","runtime_sha256","scope_settings_sha256"):
        r[k]="a"*64
    return r

class Test(unittest.TestCase):
    def invoke(self, change=None, trace=TRACE, baseline=TRACE):
        a=receipt(); b=copy.deepcopy(a)
        b.update(admission_id="b",factor="pinned65536",pinned_env="65536",env_before_hip_init=True)
        if change: change(a,b)
        with tempfile.TemporaryDirectory() as td:
            paths=[]
            for i,(r,t) in enumerate(((a,baseline),(b,trace))):
                rb=Path(td)/f"{i}.json"; tb=Path(td)/f"{i}.trace"
                data=t.encode(); tb.write_bytes(data)
                r["trace_sha256"]=hashlib.sha256(data).hexdigest()
                rb.write_text(json.dumps(r))
                paths.extend((str(rb),str(tb)))
            return subprocess.run([sys.executable,str(SCRIPT),*paths],capture_output=True,text=True)
    def test_valid(self):
        p=self.invoke(); self.assertEqual(p.returncode,0,p.stderr)
        r=json.loads(p.stdout)
        self.assertEqual(r["baseline"]["decode"]["entries_per_token"],.5)
        self.assertIsNone(r["baseline"]["load"]["entries_per_token"])
        self.assertEqual(r["delta_per_second"]["decode"],0)
    def test_zero_restore(self):
        p=self.invoke(trace=TRACE.replace("svm_range_restore_work","other"))
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(json.loads(p.stdout)["variant"]["decode"]["entries"],0)
    def test_fail(self):
        cases=[
          lambda a,b:b.update(lost_events=1),lambda a,b:b.update(overruns=1),lambda a,b:b.update(dropped_events=1),
          lambda a,b:b.update(complete=False),lambda a,b:b.update(stop_reason="interrupted"),
          lambda a,b:b.update(workload_sha256="b"*64),lambda a,b:b["phases"][2].update(tokens=0),
          lambda a,b:b["phases"][2].update(tokens=3),lambda a,b:b.update(pressure_stop=True),
          lambda a,b:b.update(owner_not_using=False),lambda a,b:b.update(peak_cgroup_bytes=41*G),
          lambda a,b:b.update(granularity_log2_pages=10),lambda a,b:b.update(no_trace_gaps=False),
          lambda a,b:b.update(env_before_hip_init=False),lambda a,b:b.update(trace_end_ns=3*10**9)]
        for c in cases:
            with self.subTest(c=c):
                p=self.invoke(c); self.assertEqual(p.returncode,2,p.stderr); self.assertEqual(p.stdout,"")
    def test_loss_partial(self):
        for t in (TRACE.replace("4/4","4/5"),TRACE[:-1],TRACE.replace("3.100000","3.000000"),TRACE.replace("work struct","wrong struct")):
            p=self.invoke(trace=t);self.assertEqual(p.returncode,2,p.stderr)
    def test_k3(self):
        def set_k3(a,b): b.update(factor="coarser",pinned_env=None,granularity_scope="process-local-proven",granularity_receipt_sha256="b"*64,granularity_log2_pages=10)
        p=self.invoke(set_k3);self.assertEqual(p.returncode,0,p.stderr)
        def no_proof(a,b): set_k3(a,b);b.update(granularity_scope="unchanged")
        p=self.invoke(no_proof);self.assertEqual(p.returncode,2,p.stderr)

    def test_mixed_modules_zero_control(self):
        mixed = TRACE.replace("svm_range_restore_work [amdgpu]", "gpu_sched_run [gpu_sched]",1).replace("svm_range_restore_work [amdgpu]", "mt792x_worker [mt792x_lib]",1).replace("svm_range_restore_work [amdgpu]", "btrfs_work [btrfs]",1).replace("function other", "function unrelated [other_module]")
        p=self.invoke(trace=mixed,baseline=mixed)
        self.assertEqual(p.returncode,0,p.stderr)
        result=json.loads(p.stdout)
        self.assertTrue(all(x["entries"]==0 for x in result["baseline"].values()))
        self.assertTrue(all(x["entries"]==0 for x in result["variant"].values()))
    def test_mixed_modules_restore_preserved(self):
        mixed=TRACE.replace("function other","function other [gpu_sched]")
        p=self.invoke(trace=mixed,baseline=mixed)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(json.loads(p.stdout)["variant"]["decode"]["entries"],1)
    def test_module_bad_or_restore_ambiguous(self):
        for t in (TRACE.replace("[amdgpu]","[not_amdgpu]",1),
                  TRACE.replace("function other","function other [gpu scheduler]"),
                  TRACE.replace("function other","function other [gpu_sched] extra"),
                  TRACE.replace("svm_range_restore_work","svm_range_restore_work.isra.0",1)):
            p=self.invoke(trace=t); self.assertEqual(p.returncode,2,p.stderr)
    def test_schema2_pinned1(self):
        def set2(a,b):
            for r in (a,b):
                r.update(schema=2,effective_env_semantics="runtime-source-confirmed",runtime_semantics_receipt_sha256="c"*64)
            b.update(factor="pinned1",pinned_env="1")
        p=self.invoke(set2)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(json.loads(p.stdout)["factor"],"pinned1")
        for mutate in (lambda a,b:b.update(schema=1),lambda a,b:a.update(schema=1),
                       lambda a,b:b.update(pinned_env="65536"),lambda a,b:b.update(env_before_hip_init=False),
                       lambda a,b:a.update(effective_env_semantics="unknown"),
                       lambda a,b:b.update(runtime_semantics_receipt_sha256="d"*64)):
            def fail(a,b): set2(a,b);mutate(a,b)
            p=self.invoke(fail);self.assertEqual(p.returncode,2,p.stderr)

if __name__=="__main__":unittest.main()
