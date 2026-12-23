"""Compare early filtering to the same feature search with late split checks."""
from architector_compiler.search import synthesize
from architector_compiler.splits import Scope, Verdict, compile_plans

CASES = {
    "overlap": ("a", "a", "b", "b"),
    "disjoint": ("a", "b", "a", "b"),
    "partial": ("a", None, "b", "c"),
    "one_group": ("a", "a", "a", "a"),
}


def reference(scope, initial, depth):
    # Independent materialization of both assignments.
    paths, inspected = synthesize(initial, depth)
    result = {Verdict.VERIFIED: set(), Verdict.UNKNOWN: set()}
    for method in ("rows", "groups"):
        keys = []
        sides = [[], []]
        for i, key in enumerate(scope.ids):
            if key not in keys:
                keys.append(key)
            index = i if method == "rows" else keys.index(key)
            sides[index % 2].append(key)
        if len(scope.ids) < 2:
            continue
        if method == "groups" and None in scope.ids:
            status = Verdict.UNKNOWN
        elif not all(sides):
            continue
        elif not scope.require_disjoint:
            status = Verdict.VERIFIED
        elif any(k is not None and k in sides[1] for k in sides[0]):
            continue
        elif None in scope.ids:
            status = Verdict.UNKNOWN
        else:
            status = Verdict.VERIFIED
        result[status].update((method,) + p for p in paths)
    return result, 2 * inspected


if __name__ == "__main__":
    print("case          late early verified pending rows     groups")
    for name, ids in CASES.items():
        scope = Scope(ids)
        expected, late = reference(scope, (), 6)
        actual, decisions, early = compile_plans(scope, (), 6)
        if expected != actual:
            raise SystemExit(f"Mismatch in {name}")
        print(f"{name:12} {late:5} {early:5} {len(actual[Verdict.VERIFIED]):8} "
              f"{len(actual[Verdict.UNKNOWN]):7} {decisions['rows']:8} {decisions['groups']}")
