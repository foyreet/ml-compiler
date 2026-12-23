from fractions import Fraction
from pathlib import Path
from itertools import product
import unittest

from architector_compiler.ir import read, review, run
from architector_compiler.objectives import scores

EX = Path(__file__).parent / "examples" / "payoff.yaml"


class TestObjectives(unittest.TestCase):
    def test_confusion_and_profit(self):
        goals = read(EX)["objectives"]
        for predictions in product("01", repeat=4):
            counts, values = scores("1100", predictions, goals)
            tp = predictions[:2].count("1")
            fp = predictions[2:].count("1")
            self.assertEqual(counts, dict(tp=tp,fp=fp,fn=2-tp,tn=2-fp))
            self.assertEqual(values["profit"], 5*tp-3*fp-2*(2-tp))
            self.assertEqual(values["recall"], Fraction(tp, 2))

    def test_zero_positives(self):
        with self.assertRaises(ValueError):
            scores("000", "011", read(EX)["objectives"])

    def test_unconfirmed_payoffs_blocked(self):
        doc = read(EX)
        doc["objectives"]["payoff"]["outcome_unaffected_by_action"] = False
        self.assertEqual(review(doc)["status"], "invalid")
        doc["objectives"].pop("payoff")
        self.assertEqual(review(doc)["status"], "blocked")

    def test_exact_tie_breaker(self):
        goals = read(EX)["objectives"]
        goals["payoff"].update(tp=1,tn=0,fp=-1,fn=0)
        _, a = scores("10","00", goals)
        _, b = scores("10","11", goals)
        self.assertEqual(a["profit"], b["profit"])
        self.assertGreater(tuple(b.values()), tuple(a.values()))

    def test_selection(self):
        report = run(EX,True)
        self.assertEqual(report["status"], "evaluated")
        keys = [(p["scores"]["profit"],p["scores"]["recall"]) for p in report["plans"]]
        self.assertEqual(keys.index(max(keys)),report["best_index"])

    def test_reverse_priority(self):
        goals = read(EX)["objectives"]
        goals.update(primary="maximize_recall", secondary="maximize_profit")
        _, values = scores("100","111",goals)
        self.assertEqual(list(values),["recall","profit"])
