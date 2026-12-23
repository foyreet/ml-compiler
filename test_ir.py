import csv
import json
from pathlib import Path
import tempfile
import unittest

from architector_compiler.ir import VALIDATOR, check, read, run, materialize

EX = Path(__file__).parent / "examples"


class IRTests(unittest.TestCase):
    def setUp(self):
        self.doc = read(EX / "first_order.yaml")

    def test_schema(self):
        VALIDATOR.check_schema(VALIDATOR.schema)
        self.assertEqual(check(self.doc), [])
        self.assertEqual(self.doc, json.loads(json.dumps(self.doc)))

    def test_no_silent_fallback(self):
        report = run(EX / "orders.yaml", True)
        self.assertEqual(report["status"], "blocked")
        paths = {item["path"] for item in report["issues"]}
        self.assertTrue({"task.prediction_at", "objectives.profit_definition",
                         "constraints.memory_mb", "constraints.inference_latency_ms",
                         "data.observed_through", "validation.cutoff"} <= paths)
        self.assertNotIn("plans", report)

    def test_errors(self):
        for section, key, val in [
            ("task", "horizon", "0d"), ("data", "entity_id", "amount"),
            ("validation", "cutoff", "2025-06-29"), ("validation", "cutoff", "2025-02-30"),
            ("data", "available_at_prediction", ["amount"]),
            ("task", "target", "channel"), ("search", "budget", 3.0),
            ("constraints", "gpu", "false"), ("data", "unknown_field", 42)]:
            with self.subTest(key=key):
                doc = read(EX / "first_order.yaml")
                doc[section][key] = val
                self.assertTrue(any(i["kind"] == "invalid" for i in check(doc)))

    def test_duplicate_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.yaml"
            path.write_text("task: {}\ntask: {}")
            with self.assertRaises(ValueError):
                read(path)

    def test_cutoffs(self):
        with (EX / "orders.csv").open() as f:
            events = list(csv.DictReader(f))
        rows, train, valid = materialize(self.doc, events)
        self.assertEqual([rows[i]["repeat_purchase"] for i in train], ["1","0","0","1"])
        self.assertEqual([rows[i]["repeat_purchase"] for i in valid], ["1","0","1"])
        self.assertEqual([r["amount"] for r in rows], ["20","80","14","33","27","24","80"])
        # Label window ends exactly on cutoff: training cannot see it.
        events.append(dict(events[0], customer_id="J", order_date="2025-03-02"))
        self.assertEqual(materialize(self.doc, events), (rows, train, valid))
        with self.assertRaises(ValueError):
            materialize(self.doc, events+[events[0]])

    def test_run(self):
        report = run(EX / "first_order.yaml", True)
        self.assertEqual(report["partition"], {"train":4,"validation":3})
        self.assertEqual(report["status"], "evaluated")
        self.assertEqual(len(report["plans"]), 4)

    def test_non_temporal(self):
        for strategy in ("random", "group"):
            doc = dict(self.doc, task={"type":"classification","entity":"customer","target":"returns"},
                       validation={"strategy":strategy},
                       data={"source":str(EX / "customers.csv"), "entity_id":"customer",
                             "features":["amount","channel"],"categorical":["channel"]})
            with tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp) / "task.json"
                file.write_text(json.dumps(doc))
                self.assertEqual(run(file)["status"], "compiled")

    def test_problem_independent_of_search(self):
        from architector_compiler.ir import review
        self.doc.pop("search")
        result = review(self.doc)
        self.assertEqual(result["unresolved"]["problem"], [])
        self.assertEqual(set(result["unresolved"]["execution"]),
                         {"search.budget", "search.seed", "search.depth"})
        self.assertEqual(result["status"], "blocked")
