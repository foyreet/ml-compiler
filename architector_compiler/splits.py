"""Split contracts for evaluating predictions on previously unseen entities."""
from dataclasses import dataclass
from enum import StrEnum

from .search import synthesize


class Verdict(StrEnum):
    VERIFIED = "verified"
    VIOLATED = "violated"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Scope:
    # IDs in input row order. None denotes an unavailable ID.
    ids: tuple[str | None, ...]
    require_disjoint: bool = True


def partition(ids, strategy):
    """Return row indices for train and test, or None for missing group keys."""
    if strategy == "rows":
        return tuple(range(0, len(ids), 2)), tuple(range(1, len(ids), 2))
    if strategy != "groups":
        raise ValueError(strategy)
    if None in ids:
        return None
    groups = dict.fromkeys(ids)
    sides = {key: i % 2 for i, key in enumerate(groups)}
    return tuple(tuple(i for i, key in enumerate(ids) if sides[key] == side)
                 for side in (0, 1))


def assess(scope, strategy):
    """Check only nonempty partitions and the specified entity constraint."""
    parts = partition(scope.ids, strategy)
    if len(scope.ids) < 2:
        return Verdict.VIOLATED
    if parts is None:
        return Verdict.UNKNOWN
    train, test = parts
    if not train or not test:
        return Verdict.VIOLATED
    if not scope.require_disjoint:
        return Verdict.VERIFIED
    left, right = ({scope.ids[i] for i in side} for side in parts)
    if (left & right) - {None}:
        return Verdict.VIOLATED
    if None in left or None in right:
        return Verdict.UNKNOWN
    return Verdict.VERIFIED


def compile_plans(scope, initial, depth):
    """Hoist split checks before row-preserving transformations.

    Return plans by status, split decisions, and estimator inspections.
    Unknown plans require validation before execution.
    """
    decisions = {s: assess(scope, s) for s in ("rows", "groups")}
    plans = {Verdict.VERIFIED: set(), Verdict.UNKNOWN: set()}
    count = 0
    for strategy, verdict in decisions.items():
        if verdict == Verdict.VIOLATED:
            continue
        paths, inspected = synthesize(initial, depth)
        count += inspected
        plans[verdict].update((strategy,) + path for path in paths)
    return plans, decisions, count
