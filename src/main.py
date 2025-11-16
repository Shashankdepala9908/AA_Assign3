# main.py
import argparse
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import pandas as pd
from pathlib import Path
import numpy as np

from preprocessing import build_preprocessor
from model_gbm import build_gbm, cv_scores
from evaluate import (
    classification_report_dict,
    plot_confusion_matrix,
    plot_roc,
    get_feature_importances,
)
from utils import set_seed, load_external_csv, save_model


def load_data(source="sklearn"):
    if source == "external":
        path = Path("data/raw/breast_cancer.csv")
        if not path.exists():
            raise FileNotFoundError("Missing CSV: place Kaggle data in data/raw/")
        df = load_external_csv(path)

        if "diagnosis" in df.columns:
            y = df["diagnosis"].map({"M": 1, "B": 0})
            X = df.drop(columns=["diagnosis"])
        elif "target" in df.columns:
            y = df["target"]
            X = df.drop(columns=["target"])
        else:
            raise ValueError("Dataset must contain target or diagnosis column")

        return X, y

    data = load_breast_cancer()
    return pd.DataFrame(data.data, columns=data.feature_names), pd.Series(data.target)


def main(args):
    set_seed(42)
    X, y = load_data(args.data)

    print("\nClass distribution:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = build_preprocessor(X_train)
    model = build_gbm()

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("gbm", model),
        ]
    )

    pipeline.fit(X_train, y_train)

    # CV check
    print("\nRunning 5-fold CV...")
    X_train_tf = preprocessor.fit_transform(X_train)
    cv_auc = cv_scores(build_gbm(), X_train_tf, y_train, scoring="roc_auc")
    print("CV ROC-AUC:", cv_auc, "| Mean:", np.mean(cv_auc))

    # Evaluation
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)

    report = classification_report_dict(y_test, y_pred, y_proba)
    print("\nTest metrics:", report)

    Path("figures").mkdir(exist_ok=True)
    plot_confusion_matrix(y_test, y_pred, out_path="figures/conf_matrix.png")
    plot_roc(y_test, y_proba, out_path="figures/roc_curve.png")

    # Feature importances
    gbm_model = pipeline.named_steps["gbm"]
    feature_names = X_train.columns.tolist()
    fi = get_feature_importances(gbm_model, feature_names, top_n=12)

    print("\nTop Features:")
    for name, val in fi:
        print(f"{name}: {val:.4f}")

    save_model(pipeline, "models/gbm_pipeline.joblib")
    print("\nModel saved: models/gbm_pipeline.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["sklearn", "external"], default="sklearn")
    args = parser.parse_args()
    main(args)
