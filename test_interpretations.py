from itertools import product, combinations
from pathlib import Path
import csv
import unittest

from architector_compiler.interpretations import ANCHOR, WINDOW, LABEL, COHORT, UNIT, interpretations
from architector_compiler.ir import contrast, review, materialize, run, read

EX = Path(__file__).parent / "examples"


class InterpretationTests(unittest.TestCase):
    def test_all_partial_assignments(self):
        domains = {ANCHOR: ["first_observed_order", "each_order"],
                   WINDOW: [True, False],
                   LABEL: ["next_order_within_horizon", "no_order_within_horizon"],
                   COHORT: ["new_customers", "all_customers", "returning_customers"],
                   UNIT: ["customer", "order"]}
        valid = []
        for a, w, label, cohort, unit in product(*domains.values()):
            if unit == "customer":
                if a == "each_order" or cohort != "new_customers":
                    continue
            elif a == "first_observed_order":
                continue
            valid.append(dict(zip(domains, (a,w,label,cohort,unit))))
        self.assertEqual(len(valid), 16)
        for vals in product(*([None]+v for v in domains.values())):
            facts = {k:v for k,v in zip(domains, vals) if v is not None}
            doc = {"task": {}, "validation": {}}
            for k,v in facts.items():
                section, field = k.split(".")
                doc[section][field] = v
            actual = interpretations(doc)
            possible = [row for row in valid if facts.items() <= row.items()]
            self.assertEqual(actual["count"], len(possible))
            if not possible:
                cores = []
                for n in range(1,len(facts)+1):
                    for keys in combinations(facts,n):
                        if any(set(core) <= set(keys) for core in cores):
                            continue
                        if not any(all(r[k] == facts[k] for k in keys) for r in valid):
                            cores.append(list(keys))
                self.assertEqual(actual["conflicts"], cores)
                continue
            self.assertEqual(actual["alternatives"], possible)
            # Pairwise separation independently checks minimal question count.
            differences = [{k for k in domains if a[k] != b[k]}
                           for a,b in combinations(possible,2)]
            questions = actual["questions"]
            self.assertTrue(all(set(questions) & diff for diff in differences))
            for n in range(len(questions)):
                for subset in combinations(domains,n):
                    self.assertTrue(any(not set(subset) & diff for diff in differences))
            self.assertEqual(actual["forced"], {k:possible[0][k] for k in domains
                             if k not in facts and all(k not in diff for diff in differences)})

    def test_cohort(self):
        doc = read(EX / "each_order.yaml")
        with (EX/"orders.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        rows.append(dict(rows[0], order_date="2025-04-03"))
        for pop, expected in (("all_customers",5),("new_customers",4),("returning_customers",1)):
            doc["validation"]["population"] = pop
            spec = review(doc)["resolved_ir"]
            self.assertEqual(len(materialize(spec,rows)[2]), expected)

    def test_preview(self):
        result = contrast(EX / "ambiguous.yaml")
        self.assertEqual(result["interpretations"]["questions"], [ANCHOR, WINDOW])
        self.assertEqual([(r["train"]["examples"], r["validation"]["positive"])
                          for r in result["contrast"]], [(4,2),(4,1),(6,2),(6,1)])
        self.assertNotIn("plans",result)
        self.assertEqual(run(EX / "ambiguous.yaml",True)["status"], "blocked")

    def test_resolution(self):
        result = run(EX / "each_order.yaml",True)
        self.assertEqual(result["status"], "evaluated")
        self.assertNotIn("prediction_at",result["ir"]["task"])
        self.assertEqual(result["resolved_ir"]["task"]["prediction_at"], "each_order")
        self.assertEqual(result["partition"], {"train":6, "validation":4})

    def test_empty_window(self):
        doc = read(EX / "each_order.yaml")
        doc["task"].update(horizon="1d",include_last_day=False)
        self.assertEqual(review(doc)["status"],"invalid")

    def test_joint_conflict(self):
        doc = read(EX / "each_order.yaml")
        doc["task"]["prediction_at"] = "first_observed_order"
        report = review(doc)
        self.assertEqual(report["status"], "invalid")
        self.assertEqual(report["interpretations"]["conflicts"], [[ANCHOR, COHORT], [ANCHOR, UNIT]])
