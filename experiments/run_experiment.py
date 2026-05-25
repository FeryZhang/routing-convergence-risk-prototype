"""Run the reproducible routing convergence risk experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import train_baseline
from src.data_generator import save_dataset
from src.evaluation import evaluate_classifier, top_k_precision
from src.model import recommend_routing_action, train_improved_model
from src.preprocessing import FEATURE_COLUMNS, make_train_test_split, scale_for_linear_model
from src.visualization import plot_feature_importance, plot_metrics, plot_roc_curves


def main() -> None:
    data_path = PROJECT_ROOT / "data" / "synthetic_routing_events.csv"
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = save_dataset(data_path, n_samples=2500, random_state=42)
    X_train, X_test, y_train, y_test = make_train_test_split(df, random_state=42)

    X_train_scaled, X_test_scaled, _ = scale_for_linear_model(X_train, X_test)
    baseline = train_baseline(X_train_scaled, y_train)
    improved = train_improved_model(X_train, y_train)

    baseline_proba = baseline.predict_proba(X_test_scaled)[:, 1]
    improved_proba = improved.predict_proba(X_test)[:, 1]
    baseline_pred = (baseline_proba >= 0.5).astype(int)
    improved_pred = (improved_proba >= 0.5).astype(int)

    metrics = [
        evaluate_classifier("logistic_regression_baseline", y_test, baseline_pred, baseline_proba),
        evaluate_classifier("random_forest_improved", y_test, improved_pred, improved_proba),
    ]
    metrics_df = pd.DataFrame(metrics)
    metrics_df["top_15pct_precision"] = [
        top_k_precision(y_test, baseline_proba, k_fraction=0.15),
        top_k_precision(y_test, improved_proba, k_fraction=0.15),
    ]
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)

    plot_metrics(metrics_df, output_dir / "metric_comparison.png")
    plot_roc_curves(y_test, baseline_proba, improved_proba, output_dir / "roc_curves.png")
    plot_feature_importance(FEATURE_COLUMNS, improved.feature_importances_, output_dir / "feature_importance.png")

    example_probability = float(improved_proba[0])
    action = recommend_routing_action(example_probability)

    print("Experiment complete.")
    print(f"Dataset saved to: {data_path.relative_to(PROJECT_ROOT)}")
    print(f"Metrics saved to: {(output_dir / 'metrics.csv').relative_to(PROJECT_ROOT)}")
    print(metrics_df.round(3).to_string(index=False))
    print(f"Example improved-model risk probability: {example_probability:.3f}")
    print(f"Suggested routing action: {action}")


if __name__ == "__main__":
    main()
