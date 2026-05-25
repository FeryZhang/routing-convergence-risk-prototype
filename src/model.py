"""Improved model for nonlinear routing convergence risk scoring."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier


def train_improved_model(X_train, y_train) -> RandomForestClassifier:
    """Train a compact nonlinear model that captures feature interactions.

    This is a lightweight stand-in for an adaptive routing intelligence module:
    it estimates whether an event is likely to converge slowly, which could be
    used by a controller to prioritize safer dampening or backup-path strategies.
    """
    model = RandomForestClassifier(
        n_estimators=160,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def recommend_routing_action(risk_probability: float, threshold: float = 0.55) -> str:
    """Translate a risk score into a simple decision-support action."""
    if risk_probability >= threshold:
        return "use adaptive dampening and prefer validated backup paths"
    return "use normal shortest-path recomputation"
