"""Metrics at a fixed false-positive rate."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, roc_auc_score


def threshold_at_fpr(y_true, scores, fpr: float = 0.01) -> float:
    """Smallest score threshold that flags at most `fpr` of the legitimate URLs."""
    benign = np.sort(np.asarray(scores)[np.asarray(y_true) == 0])
    index = int(np.ceil((1 - fpr) * len(benign))) - 1
    return float(benign[min(max(index, 0), len(benign) - 1)])


def rates_on_slice(y_true, scores, threshold: float, mask) -> dict:
    """Recall and FPR on a subset of rows, at a threshold chosen on all rows."""
    y_true, scores, mask = np.asarray(y_true), np.asarray(scores), np.asarray(mask, dtype=bool)
    predicted = scores > threshold
    phish, benign = mask & (y_true == 1), mask & (y_true == 0)
    return {
        "recall": float(predicted[phish].mean()) if phish.any() else float("nan"),
        "FPR": float(predicted[benign].mean()) if benign.any() else float("nan"),
    }


def metrics_at_fpr(y_true, scores, fpr: float = 0.01, threshold: float | None = None) -> dict:
    """Recall at the threshold (a URL is phishing when score > threshold),
    plus ROC-AUC and accuracy / precision / F1 at the same threshold."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    if threshold is None:
        threshold = threshold_at_fpr(y_true, scores, fpr)
    predicted = (scores > threshold).astype(int)
    return {
        "recall@1%FPR": float(predicted[y_true == 1].mean()),
        "FPR": float(predicted[y_true == 0].mean()),
        "ROC-AUC": float(roc_auc_score(y_true, scores)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "F1": float(f1_score(y_true, predicted, zero_division=0)),
        "threshold": threshold,
    }
