# model_gbm.py
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
import numpy as np


def build_gbm(**kwargs):
    params = dict(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=42,
        n_iter_no_change=10,
        validation_fraction=0.1,
        tol=1e-4,
    )
    params.update(kwargs)
    return GradientBoostingClassifier(**params)


def cv_scores(model, X, y, cv=5, scoring="roc_auc"):
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    return cross_val_score(model, X, y, cv=skf, scoring=scoring)
