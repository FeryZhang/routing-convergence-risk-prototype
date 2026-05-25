# Methodology

## Objective

The objective is to estimate whether a routing update event is likely to fall into a high convergence-risk category. The prototype focuses on one measurable task: binary risk classification for slow routing convergence.

## Synthetic data design

Each generated row represents one routing event after a link-cost change, link failure, or traffic surge. The feature set is intentionally compact:

- `n_nodes`: approximate network size.
- `avg_degree`: average connectivity.
- `traffic_load`: normalized load between 0 and 1.
- `link_failures`: number of affected links.
- `path_stretch`: relative increase in path length.
- `route_churn`: amount of routing-table update activity.
- `control_msg_rate`: estimated routing control-message intensity.
- `qos_priority`: coarse priority class.
- `policy_constraints`: number of policy restrictions.
- `backup_path_ratio`: availability of backup paths.

The synthetic convergence time is generated from a transparent formula that combines linear terms, nonlinear interactions, and random noise. A high-risk label is assigned to the top quartile of convergence times.

## Baseline method

The baseline is logistic regression with standardized features and class balancing. It represents a simple, interpretable statistical model for risk scoring.

## Improved method

The improved method is a compact random forest. It is used because routing convergence risk is likely to involve nonlinear interactions, such as high traffic load combined with multiple failures and low backup-path availability. The model is deliberately small enough to run quickly on a laptop.

## Evaluation metrics

The experiment reports:

- Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC
- Top-15% precision

Top-15% precision is included because a network operator or controller may care most about correctly prioritizing the highest-risk events.

## Reproducibility

The experiment uses a fixed random seed and writes all generated data and outputs to local folders. The command below reproduces the full run:

```bash
python experiments/run_experiment.py
```
