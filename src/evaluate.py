"""Evaluation metrics for the churn classifier."""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(model, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Accuracy, precision, recall, F1 (positive class = churn) and ROC-AUC."""
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, y_proba)),
    }


def confusion(model, X: pd.DataFrame, y: pd.Series) -> dict[str, int]:
    """Confusion-matrix counts, named so they are easy to read in a report."""
    tn, fp, fn, tp = confusion_matrix(y, model.predict(X), labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def majority_baseline_accuracy(y: pd.Series) -> float:
    """Accuracy of a model that always predicts the majority class."""
    share = float(y.mean())
    return max(share, 1 - share)
