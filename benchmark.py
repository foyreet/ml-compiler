"""Bounded differential benchmark. Run from the repository root."""
import csv
import warnings
from itertools import product
from random import Random
from statistics import median
from time import perf_counter_ns

from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from architector_compiler.runtime import describe, estimator
from architector_compiler.space import (Schema, TRANSFORMS, MODELS, NUMERIC,
                                        ENCODE, FILL, compile_space)
from datasets import tables


def brute(schema, depth):
    # Independent executable reference for the *declared* operator domains.
    for n in range(depth + 1):
        for prefix in product(TRANSFORMS, repeat=n):
            missing, mixed = schema.missing, schema.mixed
            for step in prefix:
                if step in ("mode", "median", "mean") and missing:
                    missing = False
                elif step in ("ordinal", "onehot") and mixed and not missing:
                    mixed = False
                elif step in NUMERIC and not (missing or mixed):
                    pass
                else:
                    break
            else:
                if not (mixed or missing):
                    for model in MODELS:
                        yield prefix + (model,)


def grammar(schema, depth):
    # Typed ports distinguish mixed from numeric. Grammar also limits
    # fill to the first position but has no input completeness information.
    for fill in [()] + [(op,) for op in FILL]:
        for encode in ([(op,) for op in ENCODE] if schema.mixed else [()]):
            for n in range(depth - len(fill) - len(encode) + 1):
                for tail in product(NUMERIC, repeat=n):
                    for model in MODELS:
                        yield fill + encode + tail + (model,)


def typed(schema, depth):
    # Imputation preserves the port type and can repeat.
    yield_count = 0
    for length in range(depth + 1):
        numeric, mixed = (0, 1) if schema.mixed else (1, 0)
        for _ in range(length):
            numeric, mixed = (numeric * (len(NUMERIC) + len(FILL)) + mixed * len(ENCODE),
                              mixed * len(FILL))
        yield_count += numeric * len(MODELS)
    return yield_count


def evaluate(schema, depth=3):
    root, states = compile_space(schema, depth)
    expected = set(brute(schema, depth))
    actual = {root.select(i) for i in range(root.count)}
    if expected != actual or len(expected) != root.count:
        raise AssertionError("loss, duplicate or false acceptance")
    baseline = set(grammar(schema, depth))
    if not expected <= baseline:
        raise AssertionError("grammar dropped a valid plan")
    universe = len(MODELS) * sum(len(TRANSFORMS)**n for n in range(depth+1))
    # Uniform random full paths, without replacement.
    hits = 0
    for seed in range(20):
        for index in Random(seed).sample(range(universe), 32):
            i, m = divmod(index, len(MODELS))
            path = (MODELS[m],)
            while i:
                i, op = divmod(i-1, len(TRANSFORMS))
                path = (TRANSFORMS[op],) + path
            hits += path in expected
    return dict(full=universe, typed=typed(schema, depth), grammar=len(baseline),
                valid=root.count, states=states, random_hits_of_640=hits)


def measure(fn):
    times = []
    for _ in range(21):
        start = perf_counter_ns()
        fn()
        times.append((perf_counter_ns()-start)/1000)
    return round(median(times), 2)


def run():
    results = []
    for name, x, y, cat in tables():
        train, test, labels, truth = train_test_split(x, y, random_state=42, test_size=.25)
        schema = describe(train, cat)
        stats = evaluate(schema)
        def compiled():
            node, _ = compile_space(schema, 3)
            return node.sample(32, 42)
        def exhaustive():
            return Random(42).sample(list(brute(schema, 3)), 32)
        paths = compiled()
        start = perf_counter_ns()
        for path in paths:
            model = estimator(path, schema, cat, train.shape[1])
            pred = model.fit(train, labels).predict(test)
            if len(pred) != len(truth) or not set(pred) <= set(labels):
                raise AssertionError((name, path))
        fit_ms = round((perf_counter_ns()-start)/1e6, 2)
        row = dict(dataset=name, mixed=int(schema.mixed), missing=int(schema.missing),
                   **stats, profile_us=measure(lambda: describe(train, cat)),
                   brute_us=measure(exhaustive), compiled_us=measure(compiled),
                   runs=len(paths), fit_predict_ms=fit_ms)
        print(row, flush=True)
        results.append(row)
    with open("results.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    warnings.simplefilter("error", RuntimeWarning)
    with threadpool_limits(limits=1):
        run()
