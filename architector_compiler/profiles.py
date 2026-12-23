"""Finite-domain task profiles. No imports or expressions in user profiles."""
from math import prod

from .interpretations import distinguish


def typed_equal(a, b):
    return type(a) is type(b) and a == b


def validate(profile, facts):
    if not isinstance(profile, dict) or set(profile) != {"name", "fields", "forbid"}:
        raise ValueError("profile must contain name, fields and forbid")
    fields = profile["fields"]
    if not isinstance(profile["name"], str) or not profile["name"].strip():
        raise ValueError("empty profile name")
    if not isinstance(fields, dict) or not fields:
        raise ValueError("no profile fields")
    for name, field in fields.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(field, dict):
            raise ValueError("invalid field")
        if set(field) != {"question", "values"} or not isinstance(field["question"],str) or not field["question"].strip():
            raise ValueError(f"invalid field: {name}")
        values = field["values"]
        if (not isinstance(values, list) or not values or type(values[0]) not in (bool, int, str)
                or any(type(v) is not type(values[0]) for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"expected distinct values of one scalar type: {name}")
    if not isinstance(profile["forbid"],list):
        raise ValueError("forbid must be a list")
    for clause in profile["forbid"] + [facts]:
        if not isinstance(clause, dict):
            raise ValueError("expected field assignments")
        for k, v in clause.items():
            if k not in fields or not any(typed_equal(v, x) for x in fields[k]["values"]):
                raise ValueError(f"value outside domain: {k}")
    if any(not clause for clause in profile["forbid"]):
        raise ValueError("empty clause excludes all assignments")


def components(profile):
    """Connected components of the constraint hypergraph in declaration order."""
    fields = profile["fields"]
    edges = {k: set() for k in fields}
    for clause in profile["forbid"]:
        for k in clause:
            edges[k].update(clause)
    visited = set()
    for k in fields:
        if k in visited:
            continue
        group, todo = set(), [k]
        while todo:
            node = todo.pop()
            if node not in group:
                group.add(node)
                todo.extend(edges[node] - group)
        visited.update(group)
        yield [key for key in fields if key in group]


def assignments(fields, clauses):
    """Backtrack over declarations. Discard a prefix only for a full forbidden match."""
    keys = list(fields)
    prefix = {}
    checks = {k: [] for k in keys}
    for clause in clauses:
        checks[max(clause, key=keys.index)].append(clause)

    def visit(i):
        if i == len(keys):
            yield prefix.copy()
            return
        k = keys[i]
        for value in fields[k]["values"]:
            prefix[k] = value
            if not any(all(prefix[f] == v for f,v in c.items()) for c in checks[k]):
                yield from visit(i+1)
        del prefix[k]

    yield from visit(0)


def solve(profile, facts):
    validate(profile, facts)
    fields = profile["fields"]
    parts = []
    for keys in components(profile):
        clauses = [c for c in profile["forbid"] if next(iter(c)) in keys]
        domain = {k:fields[k] for k in keys}
        options = list(assignments(domain, clauses))
        if not options:
            raise ValueError(f"inconsistent profile rules: {keys}")
        part = distinguish(options, {k:facts[k] for k in keys if k in facts})
        parts.append(part)
    count = prod(p["count"] for p in parts)
    if not count:
        return {"status":"inconsistent", "count":0,
                "conflicts":[c for p in parts for c in p.get("conflicts", [])]}
    forced = {k:v for p in parts for k,v in p["forced"].items()}
    questions = {k for p in parts for k in p["questions"]}
    choices = {k:v for p in parts for k,v in p["options"].items()}
    return {"status":"unique" if count == 1 else "ambiguous", "count":count,
            "forced":forced, "components":len(parts),
            "questions":[{"field":k, "prompt":fields[k]["question"], "choices":choices[k]}
                         for k in fields if k in questions]}


def bind(profile, doc):
    """Read declared facts from an IR draft. Only fill logically forced fields."""
    from copy import deepcopy
    from .ir import VALIDATOR

    validate(profile, {})
    errors = list(VALIDATOR.iter_errors(doc))
    if errors:
        raise ValueError(errors[0].message)
    facts = {}
    properties = VALIDATOR.schema["properties"]
    for key, field in profile["fields"].items():
        group, _, name = key.partition(".")
        target = properties.get(group, {}).get("properties", {}).get(name)
        if not target:
            raise ValueError(f"profile field outside IR: {key}")
        for value in field["values"]:
            if not VALIDATOR.evolve(schema=target).is_valid(value):
                raise ValueError(f"incompatible profile value: {key}={value}")
        if name in doc.get(group, {}):
            facts[key] = doc[group][name]
    result = solve(profile, facts)
    resolved = deepcopy(doc)
    for key, value in result.get("forced", {}).items():
        group, name = key.split(".")
        resolved.setdefault(group, {})[name] = value
    return {"profile":profile["name"], "facts":facts, **result}, resolved


def apply(profile, doc, directory, *, execute=False, check_only=False):
    from .ir import review, run_document

    analysis, resolved = bind(profile, doc)
    report = {"profile_analysis":analysis, "draft":doc}
    if analysis["status"] != "unique":
        return {**report, "status":"invalid" if analysis["status"] == "inconsistent" else "blocked"}
    evaluated = review(resolved) if check_only else run_document(resolved, directory, execute)
    return {**report, **evaluated}


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    from .ir import read
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile")
    parser.add_argument("facts", nargs="?")
    parser.add_argument("--ir", help="Resolve IR draft against this profile")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    if (args.ir and args.facts) or ((args.run or args.compile) and not args.ir):
        parser.error("use PROFILE [FACTS] or PROFILE --ir DRAFT [--compile | --run]")
    try:
        model = read(args.profile)
        if args.ir:
            result = apply(model, read(args.ir), Path(args.ir).parent,
                           execute=args.run, check_only=not (args.run or args.compile))
        else:
            facts = read(args.facts) if args.facts else {}
            analysis = solve(model, facts)
            result = {"profile":model["name"], "facts":facts, **analysis}
    except (ValueError, TypeError, KeyError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    raise SystemExit(0 if result["status"] in ("unique","ready","compiled","evaluated") else 2)
