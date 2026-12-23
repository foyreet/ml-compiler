from itertools import product
from pathlib import Path
import unittest

from sklearn.utils import get_tags

from architector_compiler.contracts import compile_contracts, Ports, NAN_SAFE
from architector_compiler.ir import read, review
from architector_compiler.profiles import apply
from architector_compiler.runtime import FACTORIES
from architector_compiler.space import MODELS, REGRESSORS, NUMERIC
from verify_contracts import verify

BASE = Path(__file__).parent


class Contracts(unittest.TestCase):
    def test_backend_metadata(self):
        for op in MODELS + REGRESSORS + NUMERIC:
            self.assertEqual(get_tags(FACTORIES[op]()).input_tags.allow_nan, op in NAN_SAFE, op)

    def test_fit_predict(self):
        for mixed, numeric_nan, cat_nan, reg in product((False, True), repeat=4):
            if cat_nan and not mixed:
                continue
            with self.subTest(mixed=mixed, numeric_nan=numeric_nan, cat_nan=cat_nan, regression=reg):
                row = verify(mixed, numeric_nan, cat_nan, reg, depth=1)
                self.assertEqual(row["missed"]+row["extra"], 0)

    def test_ir(self):
        doc = read(BASE/"examples/delivery_contracts.yaml")
        profile = read(BASE/"profiles/delivery.yaml")
        result = apply(profile,doc,BASE/"examples",execute=True)
        self.assertEqual(result["policy"],"contracts")
        self.assertEqual(result["count"],112)
        self.assertEqual(result["status"],"evaluated")
        doc["search"]["policy"] = "unknown"
        self.assertEqual(review(doc)["status"],"invalid")

    def test_mixed_depth_zero(self):
        root, _ = compile_contracts(Ports(True, True),0)
        self.assertEqual(root.count,0)

    def test_nan_paths(self):
        root, _ = compile_contracts(Ports(False,True),2)
        paths = {root.select(i) for i in range(root.count)}
        self.assertEqual(len(paths),root.count)
        self.assertIn(("standard","mean","svm"),paths)
        self.assertIn(("mean","mode","tree"),paths)
        self.assertIn(("tree",),paths)
        self.assertNotIn(("standard","svm"),paths)
        self.assertNotIn(("l1","mode","tree"),paths)
        self.assertEqual(root.count,423)
