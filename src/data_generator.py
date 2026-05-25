"""Synthetic data generator for routing convergence risk events.

The generator creates event-level records that resemble post-failure routing
updates in a large network. It is intentionally synthetic so that the prototype
is reproducible and does not claim access to private operator data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def generate_routing_events(n_samples: int = 2500, random_state: int = 42) -> pd.DataFrame:
    """Generate synthetic routing convergence observations.

    Each row represents one routing update event after a link-cost change,
    link failure, or traffic surge. The target is a binary high-risk label
    indicating whether convergence time is unusually long.
    """
    rng = np.random.default_rng(random_state)

    n_nodes = rng.integers(60, 900, n_samples)
    avg_degree = rng.uniform(2.2, 9.5, n_samples)
    traffic_load = rng.beta(2.2, 2.0, n_samples)
    link_failures = rng.poisson(1.2 + 2.4 * traffic_load, n_samples).clip(0, 10)
    path_stretch = rng.normal(1.08 + 0.16 * traffic_load + 0.018 * link_failures, 0.08, n_samples).clip(1.0, 2.2)
    route_churn = rng.gamma(shape=2.0 + 0.3 * link_failures, scale=7.0, size=n_samples)
    control_msg_rate = rng.normal(35 + 0.08 * n_nodes + 13 * link_failures + 28 * traffic_load, 18, n_samples).clip(5, None)
    qos_priority = rng.integers(0, 3, n_samples)
    policy_constraints = rng.poisson(0.6 + 1.1 * (qos_priority == 2), n_samples).clip(0, 5)
    backup_path_ratio = rng.beta(2.0 + avg_degree / 5, 2.8, n_samples).clip(0.02, 0.98)

    # A stylized convergence-time process with nonlinear interactions.
    convergence_time_ms = (
        40
        + 0.055 * n_nodes
        + 22 * link_failures
        + 75 * traffic_load
        + 95 * (path_stretch - 1)
        + 1.6 * route_churn
        + 0.32 * control_msg_rate
        + 18 * policy_constraints
        - 55 * backup_path_ratio
        - 4.5 * avg_degree
        + 125 * ((traffic_load > 0.74) & (backup_path_ratio < 0.36))
        + 95 * ((avg_degree < 4.0) & (link_failures >= 3))
        + 70 * ((path_stretch > 1.32) & (policy_constraints >= 2))
        + rng.normal(0, 30, n_samples)
    ).clip(15, None)

    threshold = np.quantile(convergence_time_ms, 0.75)
    high_convergence_risk = (convergence_time_ms >= threshold).astype(int)

    return pd.DataFrame(
        {
            "n_nodes": n_nodes,
            "avg_degree": avg_degree,
            "traffic_load": traffic_load,
            "link_failures": link_failures,
            "path_stretch": path_stretch,
            "route_churn": route_churn,
            "control_msg_rate": control_msg_rate,
            "qos_priority": qos_priority,
            "policy_constraints": policy_constraints,
            "backup_path_ratio": backup_path_ratio,
            "convergence_time_ms": convergence_time_ms,
            "high_convergence_risk": high_convergence_risk,
        }
    )


def save_dataset(output_path: str | Path, n_samples: int = 2500, random_state: int = 42) -> pd.DataFrame:
    """Generate and save the synthetic dataset as a CSV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_routing_events(n_samples=n_samples, random_state=random_state)
    df.to_csv(output_path, index=False)
    return df
