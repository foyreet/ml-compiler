"""Independent exhaustive reference for the toy language."""
from itertools import product
from architector_compiler.search import synthesize


def valid(path, initial):
    missing = "complete" not in initial
    categorical = "numeric" not in initial
    for step in path[:-1]:
        if step == "impute":
            missing = False
        elif step == "encode":
            if missing:
                return False
            categorical = False
        elif step == "scale":
            if missing or categorical:
                return False
        else:
            raise ValueError(step)
    return (path[-1] == "native" or
            (path[-1] == "tree" and not missing) or
            (path[-1] == "linear" and not (missing or categorical)))


def exhaustive(initial, depth):
    accepted = set()
    count = 0
    for length in range(depth + 1):
        for prefix in product(("impute", "encode", "scale"), repeat=length):
            for model in ("linear", "tree", "native"):
                path = prefix + (model,)
                count += 1
                if valid(path, initial):
                    accepted.add(path)
    return accepted, count


STATES = ((), ("complete",), ("numeric",), ("complete", "numeric"))

if __name__ == "__main__":
    print("input                 baseline  guided   valid  lost  extra  reduction")
    for initial in STATES:
        ref, total = exhaustive(initial, 6)
        got, inspected = synthesize(initial, 6)
        print(f"{'+'.join(initial) or 'mixed+missing':21} {total:8} {inspected:7} "
              f"{len(got):7} {len(ref-got):5} {len(got-ref):6} {1-inspected/total:9.1%}")
        if ref != got:
            raise SystemExit("Candidate sets differ")
