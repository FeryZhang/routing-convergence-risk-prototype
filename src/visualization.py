"""Visualization utilities for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import RocCurveDisplay


def plot_metrics(metrics_df: pd.DataFrame, output_path: str | Path) -> None:
    """Save a bar chart comparing model metrics."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ax = metrics_df.set_index("model")[["f1", "roc_auc", "recall"]].plot(kind="bar", figsize=(8, 4))
    ax.set_ylim(0, 1)
    ax.set_title("Routing convergence risk model comparison")
    ax.set_ylabel("Score")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_roc_curves(y_test, baseline_proba, improved_proba, output_path: str | Path) -> None:
    """Save ROC curves for the baseline and improved models."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, baseline_proba, name="Baseline", ax=ax)
    RocCurveDisplay.from_predictions(y_test, improved_proba, name="Improved", ax=ax)
    ax.set_title("ROC curve comparison")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(feature_names, importances, output_path: str | Path) -> None:
    """Save a feature-importance chart for the improved model."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    importance_df = importance_df.sort_values("importance", ascending=True)
    ax = importance_df.plot.barh(x="feature", y="importance", legend=False, figsize=(8, 5))
    ax.set_title("Improved model feature importance")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
