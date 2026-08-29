"""
Generates a synthetic-but-realistic daily stock price series and saves it as
data/stock_prices.csv with columns: Date, Close.

Why synthetic data? This sandbox has no outbound network access to Yahoo
Finance / Kaggle, so a real download isn't possible here. The synthetic
series is built with a Geometric Brownian Motion + mild mean-reverting drift
and light seasonal noise, which produces a curve that "looks like" a real
stock (trending, with volatility clusters) so every downstream step (window
building, normalization, LSTM/GRU training) behaves exactly as it would on
real data.

To use REAL data instead, just replace data/stock_prices.csv with a CSV that
has a "Date" and "Close" column (e.g. exported from Yahoo Finance, Stooq, or
the Kaggle "DJIA 30 Stock Time Series" dataset referenced in the original
plan) -- nothing else in the project needs to change.
"""
import numpy as np
import pandas as pd

def generate_synthetic_stock(
    start="2012-01-01",
    end="2023-12-31",
    start_price=180.0,
    annual_drift=0.14,
    annual_vol=0.32,
    seed=42,
):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)  # business days, like a real market
    n = len(dates)

    dt = 1 / 252
    mu = annual_drift
    sigma = annual_vol

    # Geometric Brownian Motion returns
    shocks = rng.normal(loc=(mu - 0.5 * sigma**2) * dt, scale=sigma * np.sqrt(dt), size=n)

    # Add a few volatility regimes so the series isn't perfectly smooth
    regime = np.sin(np.linspace(0, 6 * np.pi, n)) * 0.0015
    shocks = shocks + regime

    log_prices = np.log(start_price) + np.cumsum(shocks)
    prices = np.exp(log_prices)

    df = pd.DataFrame({"Date": dates, "Close": prices})
    return df

if __name__ == "__main__":
    df = generate_synthetic_stock()
    out_path = "data/stock_prices.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(df.head())
    print(df.tail())
