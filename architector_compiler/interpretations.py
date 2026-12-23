"""Exact clarification of a finite set of admissible task interpretations."""
from itertools import combinations
from pathlib import Path
from functools import cache


def subsets(keys):
    for size in range(1, len(keys)+1):
        yield from combinations(keys, size)


def distinguish(options, facts):
    """Find a smallest fixed question set, or all minimal conflicts.

    Options must be distinct, total assignments over the same small set of keys.
    Unbounded fields such as column names do not belong in this solver.
    """
    if not options:
        raise ValueError("empty language")
    keys = tuple(options[0])
    if any(row.keys() != options[0].keys() for row in options) or not facts.keys() <= options[0].keys():
        raise ValueError("inconsistent keys")

    def projection(rows, fields):
        return {tuple(row[k] for k in fields) for row in rows}

    if len(projection(options, keys)) != len(options):
        raise ValueError("duplicate assignment")

    def matches(row, fields):
        return all(row[k] == facts[k] for k in fields)

    possible = [row for row in options if matches(row, facts)]
    if not possible:
        conflicts = []
        for fields in subsets(tuple(k for k in keys if k in facts)):
            if any(set(c) <= set(fields) for c in conflicts):
                continue
            if not any(matches(row, fields) for row in options):
                conflicts.append(list(fields))
        return {"status": "inconsistent", "count": 0, "conflicts": conflicts}
    forced, choices = {}, {}
    for k in keys:
        if k in facts:
            continue
        values = list(dict.fromkeys(row[k] for row in possible))
        if len(values) == 1:
            forced[k] = values[0]
        else:
            choices[k] = values
    questions = []
    if len(possible) > 1:
        questions = list(next(fields for fields in subsets(tuple(choices))
                              if len(projection(possible, fields)) == len(possible)))
    return {"status": "ambiguous" if questions else "unique", "count": len(possible),
            "forced": forced, "questions": questions, "options": choices,
            "alternatives": possible}


ANCHOR = "task.prediction_at"
WINDOW = "task.include_last_day"
LABEL = "task.label"
COHORT = "validation.population"
UNIT = "task.observation_unit"


@cache
def order_options(single_day):
    from .profiles import assignments, validate
    import yaml

    resource = Path(__file__).with_name("profiles") / "orders.yaml"
    profile = yaml.safe_load(resource.read_text(encoding="utf8"))
    if single_day:
        profile["forbid"].append({WINDOW: False})
    validate(profile, {})
    return list(assignments(profile["fields"], profile["forbid"]))


def interpretations(doc):
    """Order events at calendar-day resolution, at most one order per customer/day."""
    options = [row.copy() for row in order_options(doc.get("task", {}).get("horizon") == "1d")]
    known = {}
    for key in options[0]:
        section, field = key.split(".")
        if field in doc.get(section, {}):
            known[key] = doc[section][field]
    return distinguish(options, known)
