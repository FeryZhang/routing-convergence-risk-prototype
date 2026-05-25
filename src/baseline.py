"""Baseline model: a simple logistic-regression risk classifier."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression


def train_baseline(X_train_scaled, y_train) -> LogisticRegression:
    """Train a lightweight linear baseline."""
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(X_train_scaled, y_train)
    return model
