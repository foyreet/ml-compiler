"""Time and quality at equal proposal budgets on bounded benchmark samples."""
import csv
import warnings
from itertools import product
from random import Random
from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from architector_compiler.runtime import describe, estimator
from architector_compiler.space import MODELS, TRANSFORMS, NUMERIC, ENCODE, compile_space
from benchmark import brute, grammar, typed
from datasets import tables


def full_paths(depth):
    for n in range(depth+1):
        for seq in product(TRANSFORMS, repeat=n):
            for m in MODELS:
                yield seq + (m,)


def port_paths(schema, depth):
    for path in full_paths(depth):
        mixed = schema.mixed
        for op in path[:-1]:
            if op in ENCODE:
                if not mixed:
                    break
                mixed = False
            elif op in NUMERIC and mixed:
                break
        else:
            if not mixed:
                yield path


def compare():
    rows = []
    for name, x, y, cat in tables():
        # Cap the repeated training workload, independent of labels.
        idx = np.random.default_rng(7).permutation(len(x))[:1000]
        a, b, u, v = train_test_split(x[idx], y[idx], random_state=42, test_size=.25)
        s = describe(a, cat)
        allowed = set(brute(s, 3))
        ports = list(port_paths(s, 3))
        if len(ports) != typed(s, 3) or not allowed <= set(ports):
            raise AssertionError("typed baseline inconsistent")
        pools = {"random": list(full_paths(3)), "typed": ports,
                 "grammar": list(grammar(s, 3)), "oracle": sorted(allowed)}
        for seed in (0, 1, 2):
            for method in (*pools, "compiled"):
                start = perf_counter()
                if method == "compiled":
                    plans = compile_space(s, 3)[0].sample(8, seed)
                else:
                    plans = Random(seed).sample(pools[method], 8)
                scores = []
                for path in plans:
                    if path not in allowed:
                        if method == "compiled":
                            raise AssertionError(path)
                        continue
                    model = estimator(path, s, cat, a.shape[1])
                    pred = model.fit(a, u).predict(b)
                    scores.append(accuracy_score(v, pred))
                rows.append(dict(dataset=name, rows=len(idx), seed=seed, method=method,
                                 proposed=len(plans), valid=len(scores),
                                 best_validation=max(scores, default=""),
                                 elapsed_ms=round(1000*(perf_counter()-start), 3)))
        print(name, flush=True)
    with open("comparison.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    warnings.simplefilter("error", RuntimeWarning)
    with threadpool_limits(limits=1):
        compare()
