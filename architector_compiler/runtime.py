"""Executable sklearn backend. All statistics and vocabularies fit on train."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeClassifier, Ridge
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (OrdinalEncoder, OneHotEncoder, StandardScaler,
                                   MinMaxScaler, RobustScaler, MaxAbsScaler,
                                   Normalizer, Binarizer, FunctionTransformer)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .space import Schema, MODELS, REGRESSORS

class FlooredGaussianNB(GaussianNB):
    """Batch Gaussian model with an absolute variance floor for constant X."""

    def fit(self, X, y, sample_weight=None):
        super().fit(X, y, sample_weight=sample_weight)
        self.var_ = np.maximum(self.var_, 1e-12)
        return self


FACTORIES = {
    "ridge_reg": Ridge,
    "tree_reg": lambda: DecisionTreeRegressor(random_state=0),
    "forest_reg": lambda: RandomForestRegressor(n_estimators=8, random_state=0),
    "nearest_reg": lambda: KNeighborsRegressor(n_neighbors=1),
    "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler,
    "maxabs": MaxAbsScaler, "l1": lambda: Normalizer(norm="l1"),
    "l2": Normalizer, "threshold": Binarizer,
    "tree": lambda: DecisionTreeClassifier(random_state=0),
    "forest": lambda: RandomForestClassifier(n_estimators=8, random_state=0),
    "nearest": lambda: KNeighborsClassifier(n_neighbors=1),
    "gaussian": FlooredGaussianNB, "ridge": RidgeClassifier, "svm": SVC,
    "bernoulli": BernoulliNB,
    "extra": lambda: ExtraTreesClassifier(n_estimators=8, random_state=0),
}


def floats(x):
    return x.astype(float)


def describe(x, categorical):
    return Schema(bool(len(categorical)), any(v != v for v in x.flat))


def estimator(path, schema, categorical, width):
    """Construct a fresh estimator for a path from compile_space."""
    cat = list(categorical)
    if len(set(cat)) != len(cat) or not set(cat) <= set(range(width)):
        raise ValueError("invalid categorical indices")
    if bool(cat) != schema.mixed:
        raise ValueError("inconsistent schema")
    num = [i for i in range(width) if i not in cat]
    missing = schema.missing
    steps = []
    for op in path[:-1]:
        if missing:
            strategy = {"mode": "most_frequent", "median": "median", "mean": "mean"}[op]
            steps.append(ColumnTransformer([
                ("num", SimpleImputer(strategy=strategy, keep_empty_features=True), num),
                ("cat", SimpleImputer(strategy="most_frequent", keep_empty_features=True), cat)
            ]))
            # ColumnTransformer emits numeric columns first.
            num = list(range(len(num)))
            cat = list(range(len(num), width))
            missing = False
        elif cat:
            encoder = {"ordinal": OrdinalEncoder(handle_unknown="use_encoded_value",
                                                  unknown_value=-1),
                       "onehot": OneHotEncoder(handle_unknown="ignore",
                                                sparse_output=False)}[op]
            steps.append(ColumnTransformer([
                ("num", FunctionTransformer(floats), num), ("cat", encoder, cat)]))
            cat = []
        else:
            if op not in ("standard", "minmax", "robust", "maxabs", "l1", "l2", "threshold"):
                raise ValueError(op)
            steps.append(FACTORIES[op]())
    if missing or cat or path[-1] not in MODELS + REGRESSORS:
        raise ValueError("incomplete or invalid plan")
    return make_pipeline(*steps, FACTORIES[path[-1]]())


def contract_ports(x, categorical):
    from .contracts import Ports
    num = [i for i in range(x.shape[1]) if i not in categorical]
    return Ports(bool(categorical), bool(np.isnan(x[:, num].astype(float)).any()))


def port_estimator(path, categorical, width):
    """Construct a typed pipeline without consulting missingness or search rules.

    sklearn checks numerical compatibility at fit time. Mixed columns must
    transition through an encoder before any numeric transformation or model.
    """
    cat = list(categorical)
    if len(set(cat)) != len(cat) or not set(cat) <= set(range(width)):
        raise ValueError("invalid categorical indices")
    num = [i for i in range(width) if i not in cat]
    steps = []
    for op in path[:-1]:
        if op in ("mode", "mean", "median"):
            strategy = "most_frequent" if op == "mode" else op
            fill = SimpleImputer(strategy=strategy, keep_empty_features=True)
            if cat:
                steps.append(ColumnTransformer([
                    ("num", fill, num),
                    ("cat", SimpleImputer(strategy="most_frequent", keep_empty_features=True), cat)
                ]))
                num = list(range(len(num)))
                cat = list(range(len(num), width))
            else:
                steps.append(fill)
        elif op in ("ordinal", "onehot") and cat:
            encoder = (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                      encoded_missing_value=-2)
                       if op == "ordinal" else OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            steps.append(ColumnTransformer([
                ("num", FunctionTransformer(floats), num), ("cat", encoder, cat)]))
            cat = []
        elif op in ("standard", "minmax", "robust", "maxabs", "l1", "l2", "threshold") and not cat:
            steps.append(FACTORIES[op]())
        else:
            raise ValueError("incompatible transformation port")
    if cat or path[-1] not in MODELS + REGRESSORS:
        raise ValueError("incompatible estimator port")
    return make_pipeline(*steps, FACTORIES[path[-1]]())
