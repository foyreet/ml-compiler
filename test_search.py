import unittest
from architector_compiler.search import synthesize
from experiment import exhaustive, STATES


class SearchTests(unittest.TestCase):
    def test_exact_sets(self):
        for depth in range(7):
            for initial in STATES:
                with self.subTest(depth=depth, initial=initial):
                    expected, total = exhaustive(initial, depth)
                    actual, count = synthesize(initial, depth)
                    self.assertEqual(expected, actual)
                    self.assertLessEqual(count, total)
                    if len(initial) == 2:
                        self.assertEqual(count, total)

    def test_order_matters(self):
        paths, _ = synthesize((), 2)
        self.assertIn(("impute", "encode", "linear"), paths)
        self.assertNotIn(("encode", "impute", "linear"), paths)
        self.assertIn(("native",), paths)
