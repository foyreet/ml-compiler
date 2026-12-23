"""Operational port contracts, independent of the canonical experiment grammar."""
from dataclasses import dataclass
from functools import cache

from .space import FILL, ENCODE, NUMERIC, MODELS, REGRESSORS, Node


@dataclass(frozen=True)
class Ports:
    categorical: bool
    numeric_nan: bool


# Fitted scalers preserve NaNs. These estimators accept them in the pinned backend.
NAN_SAFE = frozenset(("standard", "robust", "minmax", "maxabs", "tree",
                      "forest", "extra", "tree_reg", "forest_reg"))


def advance(state, op):
    if op in FILL:
        return Ports(state.categorical, False)
    if op in ENCODE and state.categorical:
        # Category nulls are encoded explicitly. Remaining NaNs are numeric.
        return Ports(False, state.numeric_nan)
    if op in NUMERIC and not state.categorical and (not state.numeric_nan or op in NAN_SAFE):
        return state
    return None


def compile_contracts(initial, depth, *, regression=False):
    if type(depth) is not int or not 0 <= depth <= 128:
        raise ValueError("depth must be an integer in [0, 128]")
    models = REGRESSORS if regression else MODELS

    @cache
    def build(state, left):
        terminals = tuple(m for m in models if not state.categorical and
                          (not state.numeric_nan or m in NAN_SAFE))
        edges = []
        if left:
            for op in FILL + ENCODE + NUMERIC:
                target = advance(state, op)
                if target is not None:
                    child = build(target, left-1)
                    if child.count:
                        edges.append((op, child))
        return Node(terminals, tuple(edges), len(terminals)+sum(c.count for _,c in edges))

    root = build(initial, depth)
    return root, build.cache_info().misses
