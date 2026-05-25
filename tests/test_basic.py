from src.data_generator import generate_routing_events
from src.model import recommend_routing_action
from src.preprocessing import FEATURE_COLUMNS, split_features


def test_data_generator_shape_and_columns():
    df = generate_routing_events(n_samples=50, random_state=7)
    assert len(df) == 50
    for col in FEATURE_COLUMNS + ["high_convergence_risk", "convergence_time_ms"]:
        assert col in df.columns


def test_split_features():
    df = generate_routing_events(n_samples=30, random_state=8)
    X, y = split_features(df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(y) == 30
    assert set(y.unique()).issubset({0, 1})


def test_recommend_routing_action():
    assert "adaptive dampening" in recommend_routing_action(0.9)
    assert "normal shortest-path" in recommend_routing_action(0.1)
