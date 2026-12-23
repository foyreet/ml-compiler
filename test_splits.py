from itertools import product
import unittest

from architector_compiler.splits import Scope, Verdict, assess, compile_plans, partition
from split_experiment import reference


class SplitTests(unittest.TestCase):
    def test_exhaustive_small_tables(self):
        for n in range(6):
            for ids in product(("a", "b", None), repeat=n):
                for required in (False, True):
                    scope = Scope(ids, required)
                    with self.subTest(scope=scope):
                        expected, late = reference(scope, (), 2)
                        plans, _, early = compile_plans(scope, (), 2)
                        self.assertEqual(plans, expected)
                        self.assertLessEqual(early, late)

    def test_known_overlap_outweighs_missing_key(self):
        scope = Scope(("a", "a", None, "b"))
        self.assertEqual(assess(scope, "rows"), Verdict.VIOLATED)
        self.assertEqual(assess(scope, "groups"), Verdict.UNKNOWN)

    def test_same_input_different_objective(self):
        ids = ("a", "a", "b", "b")
        self.assertEqual(assess(Scope(ids, False), "rows"), Verdict.VERIFIED)
        self.assertEqual(assess(Scope(ids), "rows"), Verdict.VIOLATED)
        self.assertEqual(partition(ids, "groups"), ((0, 1), (2, 3)))
