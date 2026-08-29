"""Tests for the metrics and the naive baseline."""
import numpy as np
import pytest
import torch
from sklearn.preprocessing import MinMaxScaler

from src.baselines import naive_last_value_forecast
from src.models import build_model
from src.train_eval import evaluate_model, regression_metrics, train_model


def test_perfect_predictions_score_zero_error():
    y = np.array([10.0, 11.0, 12.0])

    m = regression_metrics(y, y)

    assert m["mse"] == 0.0
    assert m["rmse"] == 0.0
    assert m["mae"] == 0.0
    assert m["mape_pct"] == 0.0


def test_metrics_are_in_real_price_units():
    y_true = np.array([100.0, 100.0])
    y_pred = np.array([110.0, 90.0])  # $10 off in both directions

    m = regression_metrics(y_true, y_pred)

    assert m["mae"] == pytest.approx(10.0)
    assert m["rmse"] == pytest.approx(10.0)
    assert m["mape_pct"] == pytest.approx(10.0)


def test_directional_accuracy_counts_correct_moves():
    last = np.array([100.0, 100.0, 100.0, 100.0])
    y_true = np.array([101.0, 99.0, 102.0, 98.0])   # up, down, up, down
    y_pred = np.array([105.0, 95.0, 90.0, 99.5])    # up, down, down, down -> 3/4

    m = regression_metrics(y_true, y_pred, last_observed=last)

    assert m["directional_accuracy_pct"] == pytest.approx(75.0)


def test_directional_accuracy_is_absent_without_last_observed():
    m = regression_metrics(np.array([1.0, 2.0]), np.array([1.0, 2.0]))

    assert "directional_accuracy_pct" not in m


@pytest.fixture
def toy_test_set():
    """A scaler plus one batch of windows over a known price series."""
    prices = np.arange(50.0, 100.0).reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(-1, 1)).fit(prices)
    scaled = scaler.transform(prices).flatten()

    lookback = 5
    X = np.stack([scaled[i:i + lookback] for i in range(len(scaled) - lookback)])
    y = scaled[lookback:]
    return (
        torch.from_numpy(X).float().unsqueeze(-1),
        torch.from_numpy(y).float().unsqueeze(-1),
        scaler,
    )


def test_naive_baseline_predicts_the_last_known_price(toy_test_set):
    X_test, y_test, scaler = toy_test_set

    result = naive_last_value_forecast(X_test, y_test, scaler)

    # prices rise by exactly 1.0 per step, so repeating the last price is
    # always off by exactly $1
    assert result["mae"] == pytest.approx(1.0, abs=1e-3)
    assert result["rmse"] == pytest.approx(1.0, abs=1e-3)


def test_naive_baseline_never_calls_a_direction(toy_test_set):
    """It predicts no change, so it can never be right about the direction."""
    X_test, y_test, scaler = toy_test_set

    result = naive_last_value_forecast(X_test, y_test, scaler)

    assert result["directional_accuracy_pct"] == 0.0


def test_evaluate_model_returns_real_price_predictions(toy_test_set):
    X_test, y_test, scaler = toy_test_set
    model = build_model("GRU", hidden_dim=8, num_layers=1)

    m = evaluate_model(model, X_test, y_test, scaler)

    assert m["y_pred"].shape == m["y_true"].shape == (X_test.shape[0],)
    np.testing.assert_allclose(m["y_true"], np.arange(55.0, 100.0), rtol=1e-4)
    assert m["rmse"] == pytest.approx(np.sqrt(m["mse"]))


def test_training_reduces_the_loss(toy_test_set):
    X_test, y_test, _ = toy_test_set
    model = build_model("LSTM", hidden_dim=16, num_layers=1)

    history, elapsed = train_model(model, X_test, y_test, num_epochs=30, lr=0.05, print_every=0)

    assert len(history) == 30
    assert history[-1] < history[0]
    assert elapsed >= 0


def test_should_stop_halts_training_early(toy_test_set):
    X_test, y_test, _ = toy_test_set
    model = build_model("GRU", hidden_dim=8, num_layers=1)

    history, _ = train_model(
        model, X_test, y_test, num_epochs=100, print_every=0, should_stop=lambda: True
    )

    assert len(history) == 1
