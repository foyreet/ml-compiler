"""Bounded synthesis of linear, single-table classification pipelines."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Operator:
    name: str
    requires: frozenset[str]


# States describe input guarantees, not estimates inferred from a sample.
TRANSFORMS = (
    Operator("impute", frozenset()),
    Operator("encode", frozenset({"complete"})),
    Operator("scale", frozenset({"complete", "numeric"})),
)
MODELS = (
    Operator("linear", frozenset({"complete", "numeric"})),
    Operator("tree", frozenset({"complete"})),
    Operator("native", frozenset()),
)


def synthesize(initial, depth):
    """Return accepted paths and number of complete candidates inspected.

    depth bounds the number of transformations before the final estimator.
    Repetitions are allowed. An estimator is inspected before its own check.
    """
    if depth < 0:
        raise ValueError("negative depth")
    accepted = set()
    inspected = 0

    def visit(state, prefix):
        nonlocal inspected
        for model in MODELS:
            inspected += 1
            if model.requires <= state:
                accepted.add(prefix + (model.name,))
        if len(prefix) == depth:
            return
        for op in TRANSFORMS:
            if op.requires <= state:
                visit(state | EFFECTS[op.name], prefix + (op.name,))

    visit(frozenset(initial), ())
    return accepted, inspected


EFFECTS = {"impute": {"complete"}, "encode": {"numeric"}, "scale": set()}
