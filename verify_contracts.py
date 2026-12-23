"""Exhaustive differential fit/predict oracle at depth two on controlled probes."""
import csv
from itertools import product
import warnings

import numpy as np
from threadpoolctl import threadpool_limits

from architector_compiler.contracts import compile_contracts
from architector_compiler.runtime import contract_ports, port_estimator, describe
from architector_compiler.space import MODELS, REGRESSORS, TRANSFORMS, compile_space


def probe(mixed, numeric_nan, cat_nan):
    x = np.array([[1.,3.],[2.,5.],[4.,9.],[7.,1.],[9.,3.],[8.,4.]])
    if numeric_nan:
        x[1,0] = np.nan
    if mixed:
        x = np.column_stack((x.astype(object), np.array(["a","b","c","b","a","d"],dtype=object)))
        if cat_nan:
            x[0,2] = np.nan
    return x, [2] if mixed else []


def verify(mixed, numeric_nan, cat_nan, regression, depth=2):
    x, cat = probe(mixed, numeric_nan, cat_nan)
    y = np.array([0,1,1,0,0,1],dtype=float)
    return dict(mixed=int(mixed), numeric_nan=int(numeric_nan), categorical_nan=int(cat_nan),
                **audit_table(x[:5], x[5:], y[:5], cat, regression, depth))


def audit_table(train, valid, labels, cat, regression=False, depth=2):
    root, states = compile_contracts(contract_ports(train,cat),depth,regression=regression)
    old, _ = compile_space(describe(train,cat),depth,regression=regression)
    predicted = {root.select(i) for i in range(root.count)}
    canonical = {old.select(i) for i in range(old.count)}
    attempted = typed = 0
    observed = set()
    for n in range(depth+1):
        for prefix in product(TRANSFORMS, repeat=n):
            for model in REGRESSORS if regression else MODELS:
                attempted += 1
                path = prefix + (model,)
                try:
                    candidate = port_estimator(path,cat,train.shape[1])
                except ValueError as exc:
                    if not str(exc).startswith("incompatible"):
                        raise
                    continue
                typed += 1
                try:
                    out = candidate.fit(train, labels).predict(valid)
                except ValueError as exc:
                    if "Input X contains NaN" not in str(exc):
                        raise
                    continue
                if len(out) != len(valid) or (not np.isfinite(out).all() if regression else not set(out) <= set(labels)):
                    raise AssertionError(path)
                observed.add(path)
    missed, extra = observed-predicted, predicted-observed
    if missed or extra or len(predicted) != root.count or not canonical <= observed:
        raise AssertionError((regression,len(missed),len(extra),
                              sorted(missed)[:2],sorted(extra)[:2]))
    return dict(regression=int(regression), depth=depth, full=attempted, typed=typed,
                canonical=len(canonical), executed=len(observed), restored=len(observed-canonical),
                missed=len(missed), extra=len(extra), states=states)


if __name__ == "__main__":
    warnings.simplefilter("error", RuntimeWarning)
    rows = []
    with threadpool_limits(limits=1):
        for args in product((False,True),repeat=4):
            if args[2] and not args[0]:
                continue
            rows.append(verify(*args))
            print(rows[-1],flush=True)
    with open("contracts.csv","w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
