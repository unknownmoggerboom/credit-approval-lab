"""Fold-local preprocessing, logistic regression and score explanations."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORIES, NUMERIC

SEED = 2026
GRID = {
    "logistic__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
    "logistic__class_weight": [None, "balanced"],
}


def logistic_pipeline() -> Pipeline:
    numeric = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline(
        [
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transform = ColumnTransformer(
        [("numeric", numeric, list(NUMERIC)), ("category", categorical, list(CATEGORIES))]
    )
    return Pipeline([("preprocess", transform), ("logistic", LogisticRegression(max_iter=2000))])


def explain(pipeline: Pipeline, frame: pd.DataFrame) -> tuple[float, dict[str, float]]:
    """Return the intercept and field contributions in log-odds for one row."""
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["logistic"]
    products = preprocess.transform(frame)[0] * model.coef_[0]
    contributions = dict(zip(NUMERIC, map(float, products[: len(NUMERIC)]), strict=True))
    encoder = preprocess.named_transformers_["category"].named_steps["encode"]
    start = len(NUMERIC)
    for field, codes in zip(CATEGORIES, encoder.categories_, strict=True):
        end = start + len(codes)
        contributions[field] = float(np.sum(products[start:end]))
        start = end
    return float(model.intercept_[0]), contributions
