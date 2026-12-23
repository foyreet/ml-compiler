"""Exhaustive backend verification on bounded subsets of the public benchmarks."""
import csv
import warnings

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from datasets import tables
from verify_contracts import audit_table


def run():
    rows = []
    for name, x, y, cat in tables():
        idx = np.random.default_rng(7).permutation(len(x))[:300]
        train, valid, labels, _ = train_test_split(x[idx], y[idx], random_state=42, test_size=.25)
        item = dict(dataset=name, train=len(train), validation=len(valid),
                    **audit_table(train,valid,labels,cat))
        rows.append(item)
        print(item,flush=True)
    with open("contracts_real.csv","w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    warnings.simplefilter("error", RuntimeWarning)
    with threadpool_limits(limits=1):
        run()
