# Limitations

This prototype is intentionally narrow and lightweight.

1. The dataset is synthetic and does not represent any real network operator.
2. Routing convergence is modeled at the event-feature level, not at the packet or protocol-message level.
3. The project does not implement a full routing protocol simulator.
4. The improved model is a random forest rather than a deep reinforcement-learning policy.
5. The decision-support action is illustrative and should not be used for operational routing changes.
6. Performance metrics should be interpreted as internal prototype results on synthetic data only.
7. The model may not generalize to real topologies, hardware constraints, routing policies, or adversarial traffic conditions.

The purpose is to show a reproducible technical implementation of a focused research idea, not to claim production readiness.
