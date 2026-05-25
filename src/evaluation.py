"""Evaluation utilities for routing convergence risk models."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def evaluate_classifier(name: str, y_true, y_pred, y_proba) -> Dict[str, float | str]:
    """Compute standard binary classification metrics."""
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def top_k_precision(y_true, y_proba, k_fraction: float = 0.15) -> float:
    """Measure how many true high-risk events appear in the top-k risk scores."""
    if not 0 < k_fraction <= 1:
        raise ValueError("k_fraction must be in (0, 1].")
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    k = max(1, int(len(y_true) * k_fraction))
    top_indices = np.argsort(y_proba)[-k:]
    return float(y_true[top_indices].mean())
