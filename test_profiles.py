from copy import deepcopy
from itertools import product
from pathlib import Path
import unittest

from architector_compiler.ir import read, review
from architector_compiler.interpretations import distinguish
from architector_compiler.profiles import apply, bind, solve

BASE = Path(__file__).parent


class Profiles(unittest.TestCase):
    def setUp(self):
        self.profile = read(BASE / "profiles/delivery.yaml")
        self.doc = read(BASE / "examples/delivery.yaml")

    def test_equivalence(self):
        for path in (BASE/"profiles/delivery.yaml", BASE/"profiles/maintenance.yaml",
                     BASE/"architector_compiler/profiles/orders.yaml"):
            p = read(path)
            fields = p["fields"]
            combos = [spec["values"] for spec in fields.values()]
            universe = [dict(zip(fields,x)) for x in product(*combos)]
            allowed = [r for r in universe if not any(c.items() <= r.items() for c in p["forbid"])]
            for partial in product(*([None]+v for v in combos)):
                facts = {k:v for k,v in zip(fields,partial) if v is not None}
                result = solve(p, facts)
                expected = distinguish(allowed, facts)
                self.assertEqual(result["count"], expected["count"])
                self.assertEqual(result["status"], expected["status"])
                if result["count"]:
                    self.assertEqual(result["forced"],expected["forced"])
                    self.assertEqual([q["field"] for q in result["questions"]], expected["questions"])
                else:
                    self.assertEqual({frozenset(c) for c in result["conflicts"]},
                                     {frozenset(c) for c in expected["conflicts"]})

    def test_factorization(self):
        profile = {"name":"wide", "fields":{}, "forbid":[]}
        for i in range(60):
            profile["fields"][str(i)] = {"question":"choose", "values":[1,2]}
        result = solve(profile, {})
        self.assertEqual(result["count"], 2**60)
        self.assertEqual(len(result["questions"]),60)

    def test_preserve_author_intent(self):
        doc = deepcopy(self.doc)
        doc["task"]["type"] = "classification"
        r = apply(self.profile, doc, BASE, execute=True)
        self.assertEqual(r["status"],"invalid")
        self.assertEqual(r["profile_analysis"]["conflicts"],[["task.type","objectives.primary"]])
        self.assertNotIn("plans",r)

    def test_reject_bad_inputs(self):
        for value in (True, 1, "other"):
            with self.assertRaises(ValueError):
                solve(self.profile, {"task.type":value})
        with self.assertRaises(ValueError):
            solve(self.profile, {"unknown":"classification"})
        with self.assertRaises(ValueError):
            bind(read(BASE/"profiles/maintenance.yaml"),self.doc)
        self.profile["forbid"].extend([{"task.type":x} for x in ("classification","regression")])
        with self.assertRaises(ValueError):
            solve(self.profile, {})

    def test_end_to_end(self):
        for goal in ("minimize_mae","minimize_rmse","maximize_macro_f1"):
            self.doc["objectives"]["primary"] = goal
            old = deepcopy(self.doc)
            result = apply(self.profile, self.doc, BASE/"examples", execute=True)
            self.assertEqual(self.doc, old)
            self.assertEqual(result["status"],"evaluated")
            values = [p["validation"] for p in result["plans"]]
            best = max if goal.startswith("maximize") else min
            self.assertEqual(values[result["best_index"]],best(values))
            self.assertEqual(result["count"],128 if best is max else 64)

    def test_static_failures(self):
        doc = deepcopy(self.doc)
        doc["task"].update(type="regression",target="duration_hours")
        doc["objectives"]["primary"]="maximize_accuracy"
        self.assertEqual(review(doc)["status"],"invalid")
        doc["objectives"].clear()
        self.assertEqual(apply(self.profile,doc,BASE,execute=True)["status"],"blocked")
