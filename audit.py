"""Check coverage, summarize reported results and reproduce peak allocation measurements."""
import csv
from itertools import product
from statistics import median, mean
import tracemalloc

from architector_compiler.space import Schema, compile_space
from benchmark import brute, evaluate
from datasets import SPECS


def peak(fn):
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def audit_contracts(names):
    from architector_compiler.contracts import Ports, compile_contracts
    for filename in ("contracts.csv", "contracts_real.csv"):
        with open(filename) as stream:
            rows = list(csv.DictReader(stream))
        if filename == "contracts_real.csv":
            assert len(rows) == len(names) and {r["dataset"] for r in rows} == names
            assert all(int(r["train"])+int(r["validation"]) <= 300 for r in rows)
        else:
            expected = {args for args in product((0,1), repeat=4) if args[0] or not args[2]}
            fields = ("mixed","numeric_nan","categorical_nan","regression")
            assert len(rows) == len(expected)
            assert {tuple(int(r[k]) for k in fields) for r in rows} == expected
        for row in rows:
            values = {k:int(v) for k,v in row.items() if k != "dataset"}
            assert values["depth"] == 2
            assert values["extra"] == values["missed"] == 0
            assert 0 <= values["canonical"] <= values["executed"] <= values["typed"] <= values["full"]
            assert values["executed"] - values["canonical"] == values["restored"]
            if "mixed" in values:
                root, states = compile_contracts(Ports(bool(values["mixed"]),bool(values["numeric_nan"])),
                                                 2, regression=bool(values["regression"]))
                assert (root.count,states) == (values["executed"],values["states"])
        print(filename, {k:sum(int(r[k]) for r in rows) for k in
                         ("full","typed","canonical","executed","restored","missed","extra")})


def audit():
    with open("results.csv") as f:
        results = list(csv.DictReader(f))
    with open("comparison.csv") as f:
        runs = list(csv.DictReader(f))
    names = set(SPECS) | {"iris", "wine", "digits", "breast_cancer"}
    audit_contracts(names)
    methods = ("random", "typed", "grammar", "oracle", "compiled")
    assert {r["dataset"] for r in results} == names and len(results) == len(names)
    expected = set(product(names, range(3), methods))
    assert {(r["dataset"], int(r["seed"]), r["method"]) for r in runs} == expected
    assert len(runs) == len(expected)
    for r in results:
        schema = Schema(bool(int(r["mixed"])), bool(int(r["missing"])))
        assert int(r["runs"]) == 32
        for k, v in evaluate(schema).items():
            assert int(r[k]) == v, (r["dataset"], k)
    for r in runs:
        assert 0 <= int(r["valid"]) <= int(r["proposed"]) == 8
        assert bool(r["best_validation"]) == bool(int(r["valid"]))
        if r["best_validation"]:
            assert 0 <= float(r["best_validation"]) <= 1
        if r["method"] in ("compiled", "oracle"):
            assert int(r["valid"]) == 8
    for k in ("full", "typed", "grammar", "valid", "runs"):
        print(k, sum(int(r[k]) for r in results))
    for k in ("profile_us", "brute_us", "compiled_us"):
        print(k, median(float(r[k]) for r in results))
    for method in methods:
        subset = [r for r in runs if r["method"] == method]
        scores = [float(r["best_validation"]) for r in subset if r["best_validation"]]
        print(method, sum(int(r["valid"]) for r in subset), len(scores), round(mean(scores), 4))
    for mixed, missing in product((False, True), repeat=2):
        schema = Schema(mixed, missing)
        print(schema, "peak Python bytes for 32 samples, brute / compiled:",
              peak(lambda: list(brute(schema, 3))[:32]),
              peak(lambda: compile_space(schema, 3)[0].sample(32)))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O")
    audit()
