# Routing Convergence Risk Prototype

## Project overview

This repository is a small research prototype for estimating whether a routing update event in a large-scale network is likely to experience slow convergence. It uses synthetic event-level data and compares a simple baseline classifier with a lightweight improved model.

The project is designed to be reproducible on a normal laptop within a few minutes. It does not require private network data or heavy deep learning frameworks.

## Research problem

**Narrow research problem:** Can lightweight machine-learning models identify high-risk routing convergence events after link failures or traffic surges using only compact network-state features?

The prototype treats routing convergence optimization as a risk-scoring problem. Instead of building a full network controller, it estimates whether a routing update is likely to converge slowly and produces a simple decision-support action.

## Why the topic matters

Large-scale networks can suffer from temporary instability after link failures, congestion changes, or policy updates. Slow convergence may increase packet loss, delay, or routing churn. A small risk-scoring module can help study when adaptive routing safeguards may be needed, while remaining simple enough for transparent experimentation.

## Repository structure

```text
routing-convergence-risk-prototype/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Quick start

```bash
python experiments/run_experiment.py
```

The script will create:

```text
data/synthetic_routing_events.csv
outputs/metrics.csv
outputs/metric_comparison.png
outputs/roc_curves.png
outputs/feature_importance.png
```

To run the basic tests:

```bash
pytest
```

## Methodology summary

1. Generate synthetic routing-update events with features such as network size, average degree, traffic load, link failures, route churn, control-message rate, policy constraints, and backup-path availability.
2. Define a binary target indicating whether convergence time is in the high-risk range.
3. Train a logistic-regression baseline.
4. Train an improved random-forest model to capture nonlinear interactions between load, failures, churn, and topology features.
5. Evaluate accuracy, precision, recall, F1, ROC-AUC, and top-15% precision for prioritizing the riskiest events.
6. Produce visual outputs for model comparison, ROC curves, and feature importance.

## Example output

A typical run prints a compact comparison similar to:

```text
Experiment complete.
Dataset saved to: data/synthetic_routing_events.csv
Metrics saved to: outputs/metrics.csv
                         model  accuracy  precision  recall    f1  roc_auc  top_15pct_precision
 logistic_regression_baseline     0.862      0.667   0.897 0.765    0.948                0.957
       random_forest_improved     0.914      0.811   0.853 0.831    0.971                0.935
Example improved-model risk probability: 0.922
Suggested routing action: use adaptive dampening and prefer validated backup paths
```

Exact values may vary slightly by environment, but the included random seed keeps the experiment stable.

## Limitations

This repository uses synthetic data and a simplified representation of routing convergence. It does not simulate packet-level behavior, full protocol dynamics, controller placement, real BGP/OSPF/IS-IS behavior, or operational constraints from a production network. The improved model is a lightweight nonlinear classifier, not a deployed reinforcement-learning controller.

## Future work

Future extensions could add a discrete-event routing simulator, compare multiple adaptive routing policies, include topology files from public datasets, evaluate robustness under distribution shift, or test reinforcement-learning policies in a controlled simulator.

## Disclaimer

This repository is a research prototype. It is intended to demonstrate a focused, reproducible technical implementation and should not be interpreted as a production network management system.
