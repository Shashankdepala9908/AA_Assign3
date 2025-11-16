# evaluate.py
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)


def classification_report_dict(y_true, y_pred, y_proba=None):
    report = dict(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred),
        recall=recall_score(y_true, y_pred),
        f1=f1_score(y_true, y_pred),
        roc_auc=roc_auc_score(y_true, y_proba[:, 1]) if y_proba is not None else None,
    )
    return report


def plot_confusion_matrix(y_true, y_pred, out_path=None):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path)

    plt.close(fig)
    return fig


def plot_roc(y_true, y_proba, out_path=None):
    fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label="ROC Curve")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path)

    plt.close(fig)
    return fig


def get_feature_importances(model, feature_names, top_n=10):
    imp = model.feature_importances_
    idx = np.argsort(imp)[::-1]
    return [(feature_names[i], imp[i]) for i in idx[:top_n]]
