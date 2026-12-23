import unittest
from itertools import product
from pathlib import Path

import numpy as np

from architector_compiler.__main__ import compile_task
from architector_compiler.runtime import estimator
from architector_compiler.space import Schema, compile_space, TRANSFORMS, MODELS
from benchmark import brute, grammar, typed


class CompilerTests(unittest.TestCase):
    def test_language_equality(self):
        for mixed, missing, depth in product((False, True), (False, True), range(5)):
            s = Schema(mixed, missing)
            with self.subTest(schema=s, depth=depth):
                root, states = compile_space(s, depth)
                reference = set(brute(s, depth))
                self.assertEqual(len(reference), root.count)
                self.assertLessEqual(states, depth+1)
                self.assertTrue(reference <= set(grammar(s, depth)))
                self.assertEqual({root.select(i) for i in range(root.count)}, reference)
                self.assertLessEqual(root.count, typed(s, depth))
                with self.assertRaises(IndexError):
                    root.select(root.count)
                with self.assertRaises(IndexError):
                    root.select(-1)

    def test_large_space(self):
        root, states = compile_space(Schema(False, False), 64)
        self.assertEqual(root.count, 8 * (7**65-1)//6)
        self.assertEqual(states, 65)
        self.assertEqual(len(set(root.sample(100))), 100)
        self.assertEqual(len(root.select(root.count-1)), 65)

    def test_budget(self):
        root, _ = compile_space(Schema(True, True), 2)
        self.assertEqual(len(set(root.sample(1000))), root.count)
        self.assertEqual(root.sample(10, 1), root.sample(10, 1))
        self.assertEqual(root.sample(0), [])
        with self.assertRaises(ValueError):
            compile_space(Schema(True, False), -1)

    def test_runtime_catalog(self):
        schema = Schema(True, True)
        x = np.array([["a", 1.], ["b", np.nan], [np.nan, 4.], ["a", 2.]], dtype=object)
        seen = set()
        root, _ = compile_space(schema, 3)
        for plan in root.sample(root.count):
            if set(plan) <= seen:
                continue
            model = estimator(plan, schema, [0], 2)
            model.fit(x, [0, 1, 1, 0])
            self.assertIn(model.predict(np.array([["unseen", 3.]], dtype=object))[0], (0, 1))
            seen.update(plan)
        self.assertEqual(seen, set(TRANSFORMS + MODELS))

    def test_task(self):
        file = Path(__file__).parent / "examples/customers.json"
        result = compile_task(file, True)
        self.assertEqual(result["count"], 384)
        self.assertEqual(len(result["plans"]), 4)
        for item in result["plans"]:
            self.assertTrue(0 <= item["validation"] <= 1)

    def test_constant_columns_gaussian(self):
        model = estimator(("threshold", "gaussian"), Schema(False, False), [], 1)
        with np.errstate(all="raise"):
            model.fit(np.ones((4, 1)), [0, 0, 1, 1])
            probabilities = model.predict_proba(np.ones((2, 1)))
        np.testing.assert_allclose(probabilities, 0.5)

    def test_no_fit_on_validation(self):
        model = estimator(("mean", "tree"), Schema(False, True), [], 1)
        model.fit(np.array([[2.], [4.], [np.nan]]), [0, 1, 1])
        model.predict(np.array([[1000.], [np.nan]]))
        self.assertEqual(model[0].transform([[np.nan]])[0, 0], 3.)
