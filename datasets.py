"""Load public benchmarks. No dataset contents are committed."""
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn import datasets

ROOT = Path(__file__).resolve().parent
SPECS = {
    "penguins": ("species", "island sex", ""),
    "titanic": ("survived", "sex embarked class who adult_male deck embark_town alone", "alive"),
    "tips": ("smoker", "sex day time", ""),
    "diamonds": ("cut", "color clarity", ""),
    "mpg": ("origin", "", "name"),
    "exercise": ("diet", "time kind", "id"),
    "planets": ("method", "", ""),
    "taxis": ("payment", "color pickup_borough dropoff_borough",
              "pickup dropoff pickup_zone dropoff_zone"),
    "attention": ("attention", "", "subject"),
    "fmri": ("event", "region", "subject"),
    "geyser": ("kind", "", ""),
}


def download():
    folder = ROOT / ".data"
    folder.mkdir(exist_ok=True)
    for line in (ROOT / "data.sha256").read_text().splitlines():
        digest, filename = line.split()
        path = folder / filename
        if not path.exists():
            url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/" + filename
            with urlopen(url, timeout=30) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"upstream changed: {filename}")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"checksum mismatch: {filename}")


def tables():
    for name in ("iris", "digits", "wine", "breast_cancer"):
        x, y = getattr(datasets, "load_" + name)(return_X_y=True)
        yield name, x, y, []
    download()
    for name, (target, categories, ignore) in SPECS.items():
        with (ROOT / ".data" / (name + ".csv")).open() as stream:
            reader = csv.DictReader(stream)
            cols = [k for k in reader.fieldnames if k and k != target and k not in ignore.split()]
            cat = [i for i, k in enumerate(cols) if k in categories.split()]
            rows = [row for row in reader if row[target]]
        x = np.array([[np.nan if not row[k] else row[k] if i in cat else float(row[k])
                       for i, k in enumerate(cols)] for row in rows],
                     dtype=object if cat else float)
        yield name, x, np.array([r[target] for r in rows]), cat
