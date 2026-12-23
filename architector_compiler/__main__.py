"""Compile a JSON task and optionally run a bounded validation experiment."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split

from .objectives import scores
from .contracts import compile_contracts
from .runtime import describe, estimator, port_estimator, contract_ports
from .space import compile_space
from .splits import Scope, Verdict, assess, partition


def compile_task(filename, execute=False):
    file = Path(filename)
    spec = json.loads(file.read_text(encoding="utf-8"))
    required = {"csv", "target", "features", "categorical", "depth", "budget", "metric"}
    if not required <= spec.keys() or spec.keys() - required - {"group", "seed"}:
        raise ValueError("missing or unsupported task fields")
    return compile_spec(file.parent / spec["csv"], spec, execute)


def read_rows(source, fields):
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("missing or duplicate headers")
        if not fields <= set(reader.fieldnames):
            raise ValueError(f"missing columns: {fields - set(reader.fieldnames)}")
        rows = list(reader)
    if not rows or any(None in r or None in r.values() for r in rows):
        raise ValueError("empty data or malformed record")
    return rows


def compile_spec(source, spec, execute):
    cols, categories = spec["features"], spec["categorical"]
    group = spec.get("group")
    if (not cols or not isinstance(cols, list) or len(set(cols)) != len(cols)
            or spec["target"] in cols or group in cols or group == spec["target"]
            or not isinstance(categories, list) or not set(categories) <= set(cols)):
        raise ValueError("invalid feature, group or target columns")
    if type(spec["budget"]) is not int or not 1 <= spec["budget"] <= 10000:
        raise ValueError("budget must be an integer in [1, 10000]")
    fields = set(cols + [spec["target"]] + ([group] if group is not None else []))
    rows = read_rows(source, fields)
    if any(not r[spec["target"]] for r in rows):
        raise ValueError("missing target")
    seed = spec.get("seed", 42)
    if group is not None:
        ids = tuple(row[group].strip() or None for row in rows)
        verdict = assess(Scope(ids), "groups")
        if verdict != Verdict.VERIFIED:
            raise ValueError(f"group separation: {verdict}")
        train, valid = map(list, partition(ids, "groups"))
    else:
        train, valid = train_test_split(range(len(rows)), random_state=seed, test_size=.25)
    return fit_plans(spec, rows, train, valid, execute)


def fit_plans(spec, rows, train, valid, execute):
    seed = spec.get("seed", 42)
    cols, categories = spec["features"], spec["categorical"]
    goals = spec.get("objectives", {})
    binary = "positive_class" in goals
    regression = spec.get("type") == "regression"
    if regression != (spec["metric"] in ("mae", "rmse")) or (regression and binary):
        raise ValueError("metric does not match task type")
    metric = {"accuracy": accuracy_score, "mae":mean_absolute_error, "rmse":root_mean_squared_error,
              "macro_f1": lambda a, b: f1_score(a, b, average="macro", zero_division=0)}.get(spec["metric"])
    if not binary and metric is None:
        raise ValueError("unknown metric")
    cat = [i for i, key in enumerate(cols) if key in categories]
    x = np.array([[np.nan if not r[c] else r[c] if c in categories else float(r[c])
                   for c in cols] for r in rows], dtype=object if cat else float)
    y = np.array([r[spec["target"]] for r in rows])
    if regression:
        y = y.astype(float)
        if not np.isfinite(y).all():
            raise ValueError("regression requires finite targets")
    elif len(set(y[train])) < 2:
        raise ValueError("training requires at least two classes")
    if binary and (len(set(y)) != 2 or goals["positive_class"] not in set(y[train])):
        raise ValueError("binary objective requires two classes and the declared positive label")
    policy = spec.get("policy", "canonical")
    if policy == "contracts":
        schema = contract_ports(x[train], cat)
        if not schema.numeric_nan and contract_ports(x[valid], cat).numeric_nan:
            raise ValueError("unexpected numeric NaN outside training contract")
        root, states = compile_contracts(schema, spec["depth"], regression=regression)
    elif policy == "canonical":
        schema = describe(x[train], cat)
        if not schema.missing and describe(x[valid], cat).missing:
            raise ValueError("validation contains missing values outside the training contract")
        root, states = compile_space(schema, spec["depth"], regression=regression)
    else:
        raise ValueError("unknown search policy")
    output = {"schema": vars(schema), "count": root.count, "states": states,
              "metric": spec["metric"], "plans": [], "policy": policy}
    best = None
    for path in root.sample(spec["budget"], seed):
        plan = {"steps": path}
        model = (port_estimator(path, cat, len(cols)) if policy == "contracts"
                 else estimator(path, schema, cat, len(cols)))
        if execute:
            pred = model.fit(x[train], y[train]).predict(x[valid])
            if binary:
                counts, values = scores(y[valid], pred, goals)
                plan["confusion"] = counts
                plan["scores"] = {k: int(v) if k == "profit" else float(v) for k,v in values.items()}
                plan["validation"] = plan["scores"][spec["metric"]]
                rank = tuple(values.values())
            else:
                plan["validation"] = float(metric(y[valid], pred))
                rank = (-plan["validation"] if regression else plan["validation"],)
            if best is None or rank > best:
                best = rank
                output["best_index"] = len(output["plans"])
        output["plans"].append(plan)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compile_task(args.task, args.run), indent=2, allow_nan=False))
