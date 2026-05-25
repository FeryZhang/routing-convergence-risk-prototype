"""Preprocessing utilities for the routing convergence prototype."""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "n_nodes",
    "avg_degree",
    "traffic_load",
    "link_failures",
    "path_stretch",
    "route_churn",
    "control_msg_rate",
    "qos_priority",
    "policy_constraints",
    "backup_path_ratio",
]
TARGET_COLUMN = "high_convergence_risk"


def split_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return model features and binary target."""
    missing = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].astype(int).copy()


def make_train_test_split(df: pd.DataFrame, test_size: float = 0.25, random_state: int = 42):
    """Create a stratified train-test split."""
    X, y = split_features(df)
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def scale_for_linear_model(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Scale features for the logistic-regression baseline."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler
