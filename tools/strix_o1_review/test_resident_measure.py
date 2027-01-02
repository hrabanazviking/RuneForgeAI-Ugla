import copy
import io
import json
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout,redirect_stderr
import resident_measure as m
UNITS=["system:a.service","system:b.service","system:c.service","user:d.service","user:e.service","user:f.service"]
def fixture():
    h={"kind":"header","version":1,"boot":"x","start":0,"duration_s":86400,"interval_s":60,"units":UNITS}
    rows=[h]
    for i in range(m.MAX_ROWS):
        unit={"id":"a"*64,"current":100+i,"peak":5000,"stat":{"anon":60,"file":40,"shmem":5},"events":{k:0 for k in m.EVENTS},"psi":{"some":0,"full":0},"high":"max","max":"max"}
        t=i*60*10**9
        rows.append({"kind":"sample","slot":i,"time":t,"end":t+1000,"units":{k:copy.deepcopy(unit) for k in UNITS},"host":{"mem_available":20000,"mem_total":40000,"psi":{"some":0,"full":0}},"overlap":False})
    return rows+[{"kind":"footer","boot":"x","end":86400*10**9+1000}]
class Test(unittest.TestCase):
    def cli(self,rows):
        raw=b"\n".join(json.dumps(r).encode() for r in rows)
        out=io.StringIO()
        with patch.object(m.Path,"open",return_value=io.BytesIO(raw)),redirect_stdout(out),redirect_stderr(io.StringIO()):
            rc=m.main(["review","fixture.jsonl"])
        return rc,json.loads(out.getvalue()) if out.getvalue() else None
    def test_complete(self):
        rc,r=self.cli(fixture())
        self.assertEqual(rc,0);self.assertTrue(r["coverage_complete"])
        self.assertEqual(r["units"][UNITS[0]]["sampled_max"],1540)
        self.assertEqual(r["units"][UNITS[0]]["lifetime_peak_max"],5000)
        self.assertIsNone(r["fence_values"])
    def test_invalid_coverage(self):
        for action in ("gap","restart","limit","reset","overlap","host","missing","clock","boot","slow"):
            with self.subTest(action=action):
                x=fixture()
                if action=="gap": x.pop(8)
                elif action=="restart": x[8]["units"][UNITS[0]]["id"]="b"*64
                elif action=="limit": x[8]["units"][UNITS[0]]["high"]=123
                elif action=="reset": x[7]["units"][UNITS[0]]["events"]["oom"]=1
                elif action=="overlap": x[8]["overlap"]=True
                elif action=="host": x[8]["host"]={}
                elif action=="missing": x[8]["units"][UNITS[0]]={"error":"inactive"}
                elif action=="clock": x[8]["time"]+=6*10**9
                elif action=="boot": x[-1]["boot"]="different"
                elif action=="slow": x[8]["end"]+=31*10**9
                rc,r=self.cli(x)
                self.assertEqual(rc,2)
                self.assertFalse(r["coverage_complete"])
                self.assertIsNone(r["fence_values"])
    def test_partial(self):
        rc,r=self.cli(fixture()[:-1]);self.assertEqual(rc,2);self.assertIsNone(r)
    def test_unit_validation(self):
        for s in ("user:../thing.service","system:--help.service","weird:a.service","system:a"):
            with self.assertRaises(ValueError):m.unit_spec(s)
    def test_bad_parsers(self):
        for text in ("anon 1\nanon 2","anon -1","anon nan"):
            with self.assertRaises(ValueError):m.kv(text)
        with self.assertRaises(ValueError):m.pressure("some total=0")
if __name__=="__main__":unittest.main()
