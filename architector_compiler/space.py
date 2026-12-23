"""Exact finite-language compiler. States are guarantees, not fitted models."""
from dataclasses import dataclass
from functools import cache
from random import Random

FILL = ("mode", "median", "mean")
ENCODE = ("ordinal", "onehot")
NUMERIC = ("standard", "minmax", "robust", "maxabs", "l1", "l2", "threshold")
MODELS = ("tree", "forest", "nearest", "gaussian", "ridge", "svm", "bernoulli", "extra")
REGRESSORS = ("ridge_reg", "tree_reg", "forest_reg", "nearest_reg")
TRANSFORMS = FILL + ENCODE + NUMERIC


@dataclass(frozen=True)
class Schema:
    mixed: bool
    missing: bool


@dataclass(frozen=True)
class Node:
    terminals: tuple[str, ...]
    edges: tuple[tuple[str, "Node"], ...]
    count: int

    def select(self, index):
        """Unrank one complete path without materializing its siblings."""
        if not 0 <= index < self.count:
            raise IndexError(index)
        if index < len(self.terminals):
            return (self.terminals[index],)
        index -= len(self.terminals)
        for op, child in self.edges:
            if index < child.count:
                return (op,) + child.select(index)
            index -= child.count
        raise AssertionError("corrupt counts")

    def sample(self, budget, seed=0):
        if budget < 0:
            raise ValueError("negative budget")
        # Sparse Fisher-Yates also handles counts larger than sys.maxsize.
        rng, moved, result = Random(seed), {}, []
        for i in range(min(budget, self.count)):
            j = rng.randrange(i, self.count)
            result.append(self.select(moved.get(j, j)))
            moved[j] = moved.get(i, i)
        return result


def compile_space(schema, depth, *, regression=False):
    """Return a shared acyclic representation and number of states visited."""
    if type(depth) is not int or not 0 <= depth <= 128:
        raise ValueError("depth must be an integer in [0, 128]")

    @cache
    def build(state, remaining):
        if state.missing:
            choices, target = FILL, Schema(state.mixed, False)
        elif state.mixed:
            choices, target = ENCODE, Schema(False, False)
        else:
            choices, target = NUMERIC, state
        terminals = (REGRESSORS if regression else MODELS) if not (state.missing or state.mixed) else ()
        edges = ()
        if remaining:
            child = build(target, remaining - 1)
            if child.count:
                edges = tuple((name, child) for name in choices)
        return Node(terminals, edges, len(terminals) + sum(n.count for _, n in edges))

    root = build(schema, depth)
    return root, build.cache_info().misses
