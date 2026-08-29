"""Data loading, normalization, and sliding-window sequence construction."""
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler


def load_close_prices(csv_path: str) -> pd.DataFrame:
    """Load a CSV with Date, Close columns, sorted by date."""
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    missing = {"Date", "Close"} - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing required column(s): {sorted(missing)}")
    if df["Close"].isna().any():
        raise ValueError(f"{csv_path} contains missing Close values")
    return df[["Date", "Close"]]


def make_sequences(values: np.ndarray, lookback: int):
    """
    Turn a 1D array of prices into (X, y) sequences using a sliding window:
    X[i] = values[i : i+lookback]   -> the past `lookback` days
    y[i] = values[i+lookback]       -> the next day's price
    """
    if lookback < 1:
        raise ValueError("lookback must be at least 1")
    if len(values) <= lookback:
        raise ValueError(
            f"need more than {lookback} observations to build sequences, got {len(values)}"
        )
    X, y = [], []
    for i in range(len(values) - lookback):
        X.append(values[i : i + lookback])
        y.append(values[i + lookback])
    return np.array(X), np.array(y)


def prepare_data(
    csv_path: str,
    lookback: int = 20,
    train_frac: float = 0.8,
    fit_scaler_on: str = "train",
):
    """
    Full pipeline: load -> scale to [-1, 1] -> build sliding windows ->
    chronological train/test split -> torch tensors.

    fit_scaler_on:
        "train" (default) fits the MinMaxScaler only on the training window, so
            no information about future prices leaks into preprocessing. Test
            values outside the training range simply scale beyond [-1, 1],
            which is what an honest out-of-sample evaluation looks like.
        "all" reproduces the original behaviour (scaler fitted on the whole
            series). Kept so earlier numbers can still be reproduced.

    Returns a dict with tensors, the fitted scaler (needed to invert
    predictions back to real price units), the target dates for each split,
    and the raw dataframe.
    """
    if fit_scaler_on not in ("train", "all"):
        raise ValueError("fit_scaler_on must be 'train' or 'all'")

    df = load_close_prices(csv_path)
    close = df["Close"].values.reshape(-1, 1)

    # Work out the split on the *raw* series first, so the scaler can be fitted
    # on the training window alone.
    n_sequences = len(close) - lookback
    split = int(n_sequences * train_frac)
    train_end = split + lookback  # exclusive index into `close`

    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.fit(close[:train_end] if fit_scaler_on == "train" else close)
    scaled = scaler.transform(close)

    X, y = make_sequences(scaled.flatten(), lookback)

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # PyTorch RNNs expect input shaped (batch, seq_len, input_size)
    X_train_t = torch.from_numpy(X_train).float().unsqueeze(-1)
    X_test_t = torch.from_numpy(X_test).float().unsqueeze(-1)
    y_train_t = torch.from_numpy(y_train).float().unsqueeze(-1)
    y_test_t = torch.from_numpy(y_test).float().unsqueeze(-1)

    # Each target y[i] corresponds to df row i + lookback.
    target_dates = df["Date"].values[lookback:]

    return {
        "df": df,
        "scaler": scaler,
        "lookback": lookback,
        "fit_scaler_on": fit_scaler_on,
        "X_train": X_train_t,
        "y_train": y_train_t,
        "X_test": X_test_t,
        "y_test": y_test_t,
        "train_dates": target_dates[:split],
        "test_dates": target_dates[split:],
        "split_index": train_end,  # index into df where the test period starts
    }
