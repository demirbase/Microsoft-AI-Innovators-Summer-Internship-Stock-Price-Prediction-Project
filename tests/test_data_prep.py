"""Tests for the data pipeline -- mostly guarding against silent leakage bugs."""
import numpy as np
import pandas as pd
import pytest

from src.data_prep import load_close_prices, make_sequences, prepare_data

LOOKBACK = 5


@pytest.fixture
def csv_path(tmp_path):
    """A tiny, strictly increasing price series -- easy to reason about."""
    dates = pd.bdate_range("2020-01-01", periods=60)
    df = pd.DataFrame({"Date": dates, "Close": np.arange(100.0, 160.0)})
    path = tmp_path / "prices.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_load_sorts_by_date(tmp_path):
    dates = pd.to_datetime(["2020-01-03", "2020-01-01", "2020-01-02"])
    path = tmp_path / "unsorted.csv"
    pd.DataFrame({"Date": dates, "Close": [3.0, 1.0, 2.0]}).to_csv(path, index=False)

    df = load_close_prices(str(path))

    assert list(df["Close"]) == [1.0, 2.0, 3.0]


def test_load_rejects_missing_close(tmp_path):
    path = tmp_path / "gappy.csv"
    pd.DataFrame({"Date": pd.bdate_range("2020-01-01", periods=3),
                  "Close": [1.0, None, 3.0]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing Close"):
        load_close_prices(str(path))


def test_make_sequences_windows_are_consecutive():
    values = np.arange(10.0)

    X, y = make_sequences(values, lookback=3)

    assert X.shape == (7, 3)
    assert y.shape == (7,)
    np.testing.assert_array_equal(X[0], [0.0, 1.0, 2.0])
    assert y[0] == 3.0
    # every target is the day right after its window
    np.testing.assert_array_equal(y, values[3:])


def test_make_sequences_rejects_too_short_series():
    with pytest.raises(ValueError, match="need more than"):
        make_sequences(np.arange(3.0), lookback=5)


def test_prepare_data_shapes_and_split(csv_path):
    data = prepare_data(csv_path, lookback=LOOKBACK, train_frac=0.8)

    n_sequences = 60 - LOOKBACK
    n_train = int(n_sequences * 0.8)
    assert data["X_train"].shape == (n_train, LOOKBACK, 1)
    assert data["y_train"].shape == (n_train, 1)
    assert data["X_test"].shape == (n_sequences - n_train, LOOKBACK, 1)
    assert len(data["test_dates"]) == data["X_test"].shape[0]


def test_split_is_chronological_not_shuffled(csv_path):
    """Every test target must come after every training target."""
    data = prepare_data(csv_path, lookback=LOOKBACK, train_frac=0.8)

    assert data["train_dates"].max() < data["test_dates"].min()


def test_train_scaler_never_sees_test_prices(csv_path):
    """
    The series rises monotonically, so if the scaler had been fitted on the
    whole thing its max would equal the final price. Fitted on the training
    window only, it must stop at the last training price -- and test values
    beyond that range must scale above 1.0.
    """
    data = prepare_data(csv_path, lookback=LOOKBACK, train_frac=0.8, fit_scaler_on="train")

    last_train_price = data["df"]["Close"].values[data["split_index"] - 1]
    assert data["scaler"].data_max_[0] == pytest.approx(last_train_price)
    assert data["y_test"].max().item() > 1.0


def test_legacy_scaler_mode_uses_full_series(csv_path):
    data = prepare_data(csv_path, lookback=LOOKBACK, train_frac=0.8, fit_scaler_on="all")

    assert data["scaler"].data_max_[0] == pytest.approx(data["df"]["Close"].max())
    assert data["y_test"].max().item() == pytest.approx(1.0)


def test_scaler_round_trips_to_real_prices(csv_path):
    data = prepare_data(csv_path, lookback=LOOKBACK, train_frac=0.8)

    recovered = data["scaler"].inverse_transform(data["y_test"].numpy()).flatten()
    expected = data["df"]["Close"].values[data["split_index"]:]

    np.testing.assert_allclose(recovered, expected, rtol=1e-5)


def test_rejects_unknown_scaler_mode(csv_path):
    with pytest.raises(ValueError, match="fit_scaler_on"):
        prepare_data(csv_path, lookback=LOOKBACK, fit_scaler_on="everything")
