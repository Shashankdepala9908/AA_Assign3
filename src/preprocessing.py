# preprocessing.py
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
import pandas as pd
import numpy as np


def build_preprocessor(X, categorical_threshold=10):
    """Creates a ColumnTransformer for numeric + categorical features."""

    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=[object]).columns.tolist()

    # treat low-cardinality numerics as categorical
    for col in X.columns:
        if col not in categorical_cols and X[col].nunique() < categorical_threshold:
            categorical_cols.append(col)
            if col in numeric_cols:
                numeric_cols.remove(col)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    if transformers:
        return ColumnTransformer(transformers=transformers, remainder="drop")
    else:
        return None
