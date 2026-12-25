import json
import tempfile
import unittest
from pathlib import Path
from toolcall.dataset import make_dataset, manifest, public_case, fingerprint
from toolcall.evaluate import baseline, tune, prompt
from toolcall.scoring import score, parse_prediction, schema_ok, report
from toolcall.infer import atomic_json, load_records, select_rows

class DataTest(unittest.TestCase):
    def test_manifest(self):
        a, b = make_dataset(), make_dataset()
        self.assertEqual(a, b)
        self.assertEqual(manifest(a)["sha256"], "897e39c8281593344081ba54893105640da7afdaefd822dd63dcb04ed2b7ae3d")
        self.assertEqual(len(a), 768)
        self.assertEqual(len({r["id"] for r in a}), len(a))
    def test_disjoint(self):
        m = manifest(make_dataset())["splits"]
        self.assertEqual(sum(len(x["families"]) for x in m.values()), len(set(sum([x["families"] for x in m.values()], []))))
    def test_gold_valid(self):
        for r in make_dataset():
            self.assertTrue(score(r, r["expected"])["exact"], r["id"])
    def test_case_conditions(self):
        for r in make_dataset():
            self.assertEqual(r["kind"] == "call", r["expected"]["tool"] is not None)
            if r["kind"] == "unavailable":
                self.assertTrue(all(t["name"].endswith("_list_profiles") for t in r["tools"]))
    def test_public_prompt_no_target(self):
        row = make_dataset()[0]
        self.assertEqual(set(public_case(row)), {"question", "tools"})
        self.assertNotIn(row["id"], prompt(public_case(row)))

class ScoringTest(unittest.TestCase):
    def setUp(self):
        self.call = next(r for r in make_dataset() if r["kind"] == "call")
        self.abstain = next(r for r in make_dataset() if r["kind"] == "missing")
    def test_reject_bad_json(self):
        for x in ('{}', '[]', 'not json', 'x {"tool":null,"arguments":{}}', '{"tool":null,"tool":"x","arguments":{}}', '{"tool":null,"arguments":{"x":NaN}}', '{"tool":true,"arguments":{}}'):
            self.assertIsNone(parse_prediction(x))
            self.assertFalse(score(self.call, x)["exact"])
    def test_reject_unknown_tool(self):
        p = {"tool":"not_available", "arguments":{}}
        self.assertFalse(score(self.call,p)["schema_valid"])
        self.assertTrue(score(self.abstain,p)["false_call"])
    def test_reject_missing_parameter(self):
        p = dict(self.call["expected"])
        p["arguments"] = {}
        self.assertFalse(score(self.call,p)["schema_valid"])
    def test_strict_types(self):
        p = dict(self.call["expected"])
        p["arguments"] = dict(p["arguments"])
        key = next(k for k, v in p["arguments"].items() if type(v) is int)
        p["arguments"][key] = True
        self.assertFalse(score(self.call,p)["schema_valid"])
    def test_valid_but_wrong(self):
        p = dict(self.call["expected"])
        p["arguments"] = dict(p["arguments"])
        key = next(k for k,v in p["arguments"].items() if type(v) is str)
        p["arguments"][key] = "DIFFERENT"
        r=score(self.call,p)
        self.assertTrue(r["schema_valid"])
        self.assertFalse(r["exact"])
    def test_null_with_payload_invalid(self):
        self.assertFalse(score(self.abstain, {"tool":None,"arguments":{"x":1}})["protocol_valid"])
    def test_missing_prediction_rejected(self):
        with self.assertRaises(ValueError):
            report([self.call], {})
    def test_expected_baselines(self):
        data = make_dataset()
        dev = [r for r in data if r["split"] == "dev"]
        test = [r for r in data if r["split"] == "test"]
        conf=tune(dev)
        self.assertEqual((conf["threshold"],conf["margin"]), (.2,0))
        result=report(test,baseline(test,threshold=conf["threshold"],margin=conf["margin"]))["overall"]
        self.assertEqual(result["n"],320)
        self.assertEqual(result["exact_accuracy"],.96875)
        self.assertEqual(result["balanced_exact"],.9375)
        self.assertEqual(result["false_call_rate_on_abstain_cases"],0)

class CheckpointTest(unittest.TestCase):
    def test_atomic_no_clobber(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"manifest.json"
            atomic_json(p, {"version": 1})
            atomic_json(p, {"version": 1})
            with self.assertRaises(ValueError):
                atomic_json(p, {"version": 2})
    def test_resume_validation(self):
        with tempfile.TemporaryDirectory() as d:
            r=select_rows("dev", 1)[0]
            p=Path(d)/f"case-{r['id']}.json"
            atomic_json(p, {"case_id":r["id"], "case_hash":fingerprint(r),"run_hash":"rr","response":"test"})
            self.assertEqual(len(load_records(d,[r],"rr")),1)
            with self.assertRaises(ValueError):
                load_records(d,[r],"wrong")
            with self.assertRaises(ValueError):
                load_records(d,[],"rr")
    def test_partial_dev_only(self):
        self.assertEqual(len(select_rows("dev", 32)),32)
        with self.assertRaises(ValueError):
            select_rows("test", 1)

if __name__=="__main__":
    unittest.main()
