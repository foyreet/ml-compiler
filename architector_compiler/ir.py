"""Architector IR: preserve drafts, reject contradictions, gate execution."""
import argparse
from collections import defaultdict
from copy import deepcopy

from .objectives import check_objectives
from .interpretations import interpretations, ANCHOR, LABEL, WINDOW, COHORT, UNIT
from datetime import date, timedelta
import json
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator, FormatChecker

SCHEMA = json.loads(Path(__file__).with_name("ir.schema.json").read_text())
VALIDATOR = Draft202012Validator(SCHEMA, format_checker=FormatChecker())


class Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = set()
        for key, _ in node.value:
            name = self.construct_object(key)
            if not isinstance(name, str) or name in keys:
                raise ValueError(f"non-string or duplicate key: {name}")
            keys.add(name)
        return super().construct_mapping(node, deep)


# Keep ISO dates as strings for JSON round trips.
Loader.yaml_implicit_resolvers = {
    k: [(tag, rx) for tag, rx in v if not tag.endswith(":timestamp")]
    for k, v in Loader.yaml_implicit_resolvers.items()
}


def read(path):
    doc = yaml.load(Path(path).read_text(encoding="utf8"), Loader=Loader)
    return json.loads(json.dumps(doc, allow_nan=False))


QUESTIONS = {
    WINDOW: "Считать повторный заказ ровно в последний день горизонта?",
    COHORT: "На каких клиентах проверяем модель: новых, ранее наблюдавшихся или всех?",
    UNIT: "На что приходится один прогноз: на клиента или на заказ?",
    "task.prediction_at": "В какой момент нужно сделать прогноз?",
    "task.label": "Какое событие и в каком окне даёт положительную метку?",
    "data.observed_through": "До какой даты включительно история заказов полна?",
    "data.available_at_prediction": "Какие признаки известны к моменту прогноза?",
    "data.features": "Какие столбцы будут входами модели?",
    "data.categorical": "Какие из признаков категориальные?",
    "validation.cutoff": "С какой даты начинается валидация?",
    "objectives.ordering": "Сравнивать по второй цели только при равенстве первой?",
    "objectives.positive_class": "Какое значение целевого столбца считается положительным?",
    "objectives.profit_definition": "Какое решение меняет прогноз и как считаются доход и затраты?",
    "version": "Какую версию IR использовать? Поддерживаются строки 0.1 и 0.2.",
    "search.depth": "Сколько преобразований разрешено перед классификатором?",
    "search.budget": "Сколько вариантов можно проверить?",
    "search.seed": "Какое целое число использовать для воспроизводимости?",
}


def resolve(doc):
    """Compute logical consequences without mutating or overwriting the draft."""
    if not VALIDATOR.is_valid(doc) or doc.get("validation", {}).get("strategy") != "temporal":
        return doc, None
    if doc.get("version") == "0.1":
        return doc, None
    analysis = interpretations(doc)
    resolved = deepcopy(doc)
    if doc.get("version") == "0.2":
        for path, value in analysis.get("forced", {}).items():
            section, field = path.split(".")
            resolved.setdefault(section, {})[field] = value
    return resolved, analysis


def check(doc):
    resolved, analysis = resolve(doc)
    return _check(resolved, analysis)


def _check(doc, analysis):
    issues = []

    def add(kind, key, message):
        issues.append({"kind": kind, "path": key, "message": message})

    for error in VALIDATOR.iter_errors(doc):
        add("invalid", ".".join(map(str, error.path)), error.message)
    if issues:
        return issues

    for key, num in doc.get("search", {}).items():
        if key != 'policy' and type(num) is not int:
            add("invalid", "search."+key, "Требуется целое число.")
    task, data, val, goals, limits = (doc.get(k, {}) for k in
                                      ("task", "data", "validation", "objectives", "constraints"))
    temporal = val.get("strategy") == "temporal"
    required = ["version", "task.type", "task.entity", "task.target", "data.source",
                "data.features", "data.categorical", "validation.strategy", "objectives.primary",
                "search.budget", "search.depth", "search.seed"]
    if doc.get("version") == "0.1" and (
            "observation_unit" in task or "include_last_day" in task or "population" in val
            or task.get("prediction_at") == "each_order" or task.get("label") == "no_order_within_horizon"):
        add("invalid", "version", "Для расширенных правил требуется IR 0.2.")
    if temporal:
        if analysis is None:
            required += [ANCHOR, LABEL]
        elif analysis["status"] == "inconsistent":
            for core in analysis["conflicts"]:
                add("invalid", core[0], "Несовместимые условия: " + ", ".join(core))
        else:
            required.extend(analysis["questions"])
        required += ["task.horizon", "data.event_time",
                     "data.entity_id", "data.observed_through", "data.available_at_prediction",
                     "validation.cutoff", "validation.future_data"]
        if "available_at_prediction" in data and "features" in data and set(data["available_at_prediction"]) != set(data["features"]):
            add("invalid", "data.available_at_prediction", "Подтверди доступность каждого признака на дату прогноза.")
        if "available_at_prediction" in data and not data["available_at_prediction"]:
            add("invalid", "data.available_at_prediction", "Нет доступных признаков.")
        if "cutoff" in val and "observed_through" in data and "horizon" in task:
            if (date.fromisoformat(data["observed_through"]) - date.fromisoformat(val["cutoff"])).days < int(task["horizon"][:-1]) - int(not task.get("include_last_day", analysis is None or task["horizon"] == "1d")):
                add("invalid", "validation.cutoff", "Нет полного горизонта для валидации.")
    elif "strategy" in val:
        if val["strategy"] == "group":
            required.append("data.entity_id")
        for key in ("population", "include_last_day", "observation_unit", "horizon", "prediction_at", "label", "event_time", "observed_through",
                    "available_at_prediction", "future_data", "cutoff"):
            if key in task or key in data or key in val:
                add("unsupported", "validation.strategy", f"Для {key} нужен временной протокол.")
    regression = task.get("type") == "regression"
    if regression and (temporal or doc.get("version") == "0.1"):
        add("unsupported", "task.type", "Регрессия требует IR 0.2 и табличную цель.")
    if regression and "secondary" in goals:
        add("unsupported", "objectives.secondary", "Регрессия поддерживает одну цель.")
    for name in ("primary", "secondary"):
        if name in goals and "type" in task and regression != goals[name].startswith("minimize_"):
            add("invalid", "objectives."+name, "Метрика несовместима с типом задачи.")
    check_objectives(goals, doc.get("version"), add, required)
    if temporal and goals.get("positive_class", "1") not in ("0", "1"):
        add("invalid", "objectives.positive_class", "Временная метка принимает значения 0 или 1.")
    for key, value in limits.items():
        if key != "gpu" or value:
            add("unsupported", "constraints."+key, "Исполнитель пока не проверяет это ограничение.")
    reserved = [k for k in (task.get("target"), data.get("entity_id"), data.get("event_time")) if k]
    if len(set(reserved)) != len(reserved) or set(reserved) & set(data.get("features", [])):
        add("invalid", "data.features", "Цель, ключ, время и признаки должны быть разделены.")
    if "features" in data and not set(data.get("categorical", [])) <= set(data["features"]):
        add("invalid", "data.categorical", "Категориальный столбец отсутствует среди признаков.")
    for path in required:
        value = doc
        for key in path.split("."):
            value = value.get(key, {})
        if value == {}:
            add("missing", path, QUESTIONS.get(path, "Нужно указать значение."))
    return issues


def materialize(doc, rows, *, summarize=False):
    """Build labels without exposing future features or incomplete windows."""
    data, task = doc["data"], doc["task"]
    end = date.fromisoformat(data["observed_through"])
    cutoff = date.fromisoformat(doc["validation"]["cutoff"])
    horizon = timedelta(days=int(task["horizon"][:-1]) - int(not task.get("include_last_day", True)))
    every = task["prediction_at"] == "each_order"
    cohort = doc["validation"].get("population", "new_customers")
    inverse = task["label"] == "no_order_within_horizon"
    orders = defaultdict(list)
    for row in rows:
        key = row[data["entity_id"]].strip()
        if not key:
            raise ValueError("empty entity id")
        when = date.fromisoformat(row[data["event_time"]])
        if when <= end:
            orders[key].append((when, row))
    out, train, valid = [], [], []
    for events in orders.values():
        events.sort(key=lambda pair: pair[0])
        first = events[0][0]
        for i in range(len(events) if every else 1):
            when, row = events[i]
            if i + 1 < len(events) and events[i+1][0] == when:
                raise ValueError("ambiguous order: multiple events on the same date")
            if end - when < horizon or (when < cutoff and cutoff - when <= horizon):
                continue
            if when >= cutoff:
                if cohort == "new_customers" and first < cutoff:
                    continue
                if cohort == "returning_customers" and first >= cutoff:
                    continue
            repeat = i+1 < len(events) and events[i+1][0] - when <= horizon
            (train if when < cutoff else valid).append(len(out))
            out.append({**{k: row[k] for k in data["features"]},
                        task["target"]: str(int(repeat != inverse))})
    if summarize:
        def describe(indices):
            return {"examples": len(indices), "positive": sum(int(out[i][task["target"]]) for i in indices)}
        return {"train": describe(train), "validation": describe(valid)}
    if not train or not valid:
        raise ValueError("empty temporal partition after censoring")
    return out, train, valid


def review(doc):
    """Separate definition of the scientific question from backend readiness."""
    resolved, analysis = resolve(doc)
    issues = _check(resolved, analysis)
    layers = {"problem": [], "execution": [], "capabilities": []}
    for issue in issues:
        if issue["kind"] == "unsupported":
            layer = "capabilities"
        elif issue["path"].split(".")[0] in ("version", "search"):
            layer = "execution"
        else:
            layer = "problem"
        layers[layer].append(issue["path"])
    status = "invalid" if any(i["kind"] == "invalid" for i in issues) else "blocked" if issues else "ready"
    result = {"status": status, "ir": doc, "unresolved": layers, "issues": issues}
    if analysis:
        result["interpretations"] = analysis
        if resolved != doc:
            result["resolved_ir"] = resolved
    return result


def contrast(path):
    """Compare candidate meanings on the same source without choosing a task."""
    doc = read(path)
    report = review(doc)
    if report["status"] == "invalid":
        return report
    analysis = report.get("interpretations")
    if not analysis or doc.get("version") != "0.2":
        raise ValueError("contrast requires a temporal IR 0.2 task")
    required = ("task.target", "task.horizon", "data.entity_id", "data.event_time",
                "data.source", "data.observed_through", "validation.cutoff")
    missing = [i["path"] for i in report["issues"] if i["path"] in required]
    if missing:
        raise ValueError("missing for contrast: " + ", ".join(missing))
    from .__main__ import read_rows
    data = doc["data"]
    rows = read_rows(Path(path).parent / data["source"], {data["entity_id"], data["event_time"]})
    previews = []
    for candidate in analysis["alternatives"]:
        resolved = deepcopy(doc)
        # The comparison only needs dates and IDs. Never return customer data.
        resolved["data"]["features"] = []
        for key, value in candidate.items():
            section, name = key.split(".")
            resolved[section][name] = value
        previews.append({"choice": candidate, **materialize(resolved, rows, summarize=True)})
    report["contrast"] = previews
    report["status"] = "compared"
    return report


def run(path, execute=False):
    return run_document(read(path), Path(path).parent, execute)


def run_document(doc, directory, execute=False):
    report = review(doc)
    if report["issues"]:
        return report
    doc = report.get("resolved_ir", doc)
    from .__main__ import fit_plans, read_rows
    data, val = doc["data"], doc["validation"]
    spec = {**doc["search"], "target": doc["task"]["target"], "features": data["features"],
            "categorical": data["categorical"], "metric": doc["objectives"]["primary"].removeprefix("maximize_")}
    spec["objectives"] = doc["objectives"]
    spec["type"] = doc["task"]["type"]
    spec["metric"] = spec["metric"].removeprefix("minimize_")
    source = Path(directory) / data["source"]
    if val["strategy"] == "temporal":
        fields = set(data["features"] + [data["entity_id"], data["event_time"]])
        rows = read_rows(source, fields)
        subset, train, valid = materialize(doc, rows)
        result = fit_plans(spec, subset, train, valid, execute)
        result["partition"] = {"train": len(train), "validation": len(valid)}
    else:
        from .__main__ import compile_spec
        if val["strategy"] == "group":
            spec["group"] = data["entity_id"]
        result = compile_spec(source, spec, execute)
    return {**report, "status": "empty" if not result["count"] else "evaluated" if execute else "compiled",
            **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--contrast", action="store_true", help="Compare aggregate labels on one CSV")
    mode.add_argument("--check", action="store_true", help="Validate without opening the data source")
    parser.add_argument("--markdown", action="store_true", help="Render a human-readable review")
    args = parser.parse_args()
    if args.markdown and not (args.check or args.contrast):
        parser.error("--markdown requires --check or --contrast")
    try:
        if args.contrast:
            report = contrast(args.file)
        elif args.check:
            report = review(read(args.file))
        else:
            report = run(args.file, args.run)
    except (ValueError, OSError, yaml.YAMLError, KeyError, OverflowError) as exc:
        report = {"status": "invalid", "error": str(exc)}
    if args.markdown:
        from .report import markdown
        print(markdown(report))
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    raise SystemExit(0 if report["status"] in ("ready", "compiled", "evaluated", "compared") else 2)
