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


def audit():
    with open("results.csv") as f:
        results = list(csv.DictReader(f))
    with open("comparison.csv") as f:
        runs = list(csv.DictReader(f))
    names = set(SPECS) | {"iris", "wine", "digits", "breast_cancer"}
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
