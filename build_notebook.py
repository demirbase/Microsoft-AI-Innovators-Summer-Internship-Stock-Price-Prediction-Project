"""Builds notebooks/Stock_Price_Prediction_LSTM_GRU.ipynb from cell definitions.

Keeping the notebook generated from a plain .py file means it stays reviewable
in git (no JSON diffs full of execution counts) and can never drift away from
the API in src/.

    python build_notebook.py
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md("""# Stock Price Prediction with PyTorch — LSTM vs GRU

A regression model that predicts the next day's closing price from the previous
`lookback` days, built twice — once with an LSTM and once with a GRU — so the two
recurrent architectures can be compared on accuracy and training speed under
identical conditions.

**Pipeline:** Data loading → preprocessing (scale + sliding window) → model
definition (LSTM & GRU) → training → evaluation (MSE/RMSE/MAE/MAPE) → comparison
against a naive baseline.

> **The one number to watch:** section 5 scores a *naive* forecast — "tomorrow's
> price is today's price" — on the same test windows. Any RNN that cannot beat
> that has not learned anything useful, no matter how small its RMSE looks.""")

code("""import sys
sys.path.append("..")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.baselines import naive_last_value_forecast
from src.config import Config
from src.data_prep import prepare_data
from src.models import build_model, count_parameters
from src.train_eval import train_model, evaluate_model

CFG = Config()          # same settings run_all.py and gui_app.py use
torch.manual_seed(CFG.seed)
print(CFG.summary())
%matplotlib inline""")

md("""## 1. Data Loading

`data/stock_prices.csv` holds real daily AMZN closing prices from 2006-01-03 to
2017-12-29 (3,019 trading days), from Kaggle's *DJIA 30 Stock Time Series*
dataset. To try a different stock, drop in any CSV with `Date` and `Close`
columns — nothing downstream needs to change.""")

code("""df = pd.read_csv("../data/stock_prices.csv", parse_dates=["Date"])
print(df.shape)
df.head()""")

code("""plt.figure(figsize=(10, 4))
plt.plot(df["Date"], df["Close"])
plt.title("AMZN closing price, 2006–2017")
plt.xlabel("Date")
plt.ylabel("Price ($)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()""")

md("""## 2. Preprocessing

Three steps:

1. **Extract** the `Close` column.
2. **Normalize** to the [-1, 1] range with `MinMaxScaler` — RNNs converge much
   faster on inputs of that magnitude.
3. **Sliding window**: build `(X, y)` pairs where `X` is the previous 20 days and
   `y` is the next day's scaled price. Split chronologically, 80% train / 20%
   test — no shuffling, so the model is only ever evaluated on the future.

One subtlety worth being explicit about: the scaler is fitted on the **training
window only** (`fit_scaler_on="train"`). Fitting it on the whole series would
leak the test period's price range into preprocessing and quietly flatter the
results. Pass `fit_scaler_on="all"` to reproduce the leaky variant and see how
much difference it makes.""")

code("""data = prepare_data(
    "../data/stock_prices.csv",
    lookback=CFG.lookback,
    train_frac=CFG.train_frac,
    fit_scaler_on=CFG.fit_scaler_on,
)

print("X_train:", data["X_train"].shape)
print("y_train:", data["y_train"].shape)
print("X_test :", data["X_test"].shape)
print("y_test :", data["y_test"].shape)
print("Test period:", str(data["test_dates"][0])[:10], "->", str(data["test_dates"][-1])[:10])""")

md("""## 3. Model Definitions

`LSTMModel` and `GRUModel` (`src/models.py`) share a single skeleton and differ
only in the recurrent cell: run the RNN over the 20-day window, take the final
hidden state, and map it through one linear layer to a predicted price. Hidden
(and cell, for LSTM) states are zero-initialized on every forward pass.

Both are built with **identical** hyperparameters — that is what makes the
comparison a fair one. The hidden size of 50 comes out of the sweep in
`tune.py` (see section 7).""")

code("""lstm_model = build_model("LSTM", hidden_dim=CFG.hidden_dim, num_layers=CFG.num_layers, dropout=CFG.dropout)
gru_model = build_model("GRU", hidden_dim=CFG.hidden_dim, num_layers=CFG.num_layers, dropout=CFG.dropout)

print(f"LSTM: {count_parameters(lstm_model):,} trainable parameters")
print(f"GRU : {count_parameters(gru_model):,} trainable parameters")
print(lstm_model)""")

md("""## 4. Training

Loss: `nn.MSELoss` (a regression problem). Optimizer: Adam. Each epoch is one
full-batch forward pass, loss, backward pass, and optimizer step. Training time
is recorded so the two architectures can be compared on speed as well as error.""")

code("""torch.manual_seed(CFG.seed)   # identical initialization for both models
lstm_model = build_model("LSTM", hidden_dim=CFG.hidden_dim, num_layers=CFG.num_layers, dropout=CFG.dropout)
print("Training LSTM...")
lstm_history, lstm_train_time = train_model(
    lstm_model, data["X_train"], data["y_train"], num_epochs=CFG.epochs, lr=CFG.lr
)""")

code("""torch.manual_seed(CFG.seed)
gru_model = build_model("GRU", hidden_dim=CFG.hidden_dim, num_layers=CFG.num_layers, dropout=CFG.dropout)
print("Training GRU...")
gru_history, gru_train_time = train_model(
    gru_model, data["X_train"], data["y_train"], num_epochs=CFG.epochs, lr=CFG.lr
)""")

md("""## 5. Evaluation — against a naive baseline

Both models are run on the held-out test windows, inverse-transformed back into
dollars, and scored with:

- **MSE / RMSE** — the headline errors, in real price units.
- **MAE** — less dominated by the most expensive days than squared error.
- **MAPE** — error as a percentage, comparable across price levels.
- **Directional accuracy** — how often the *direction* of the next move is right.
  This is the metric that would matter if a forecast ever informed a decision;
  around 50% means coin-flip.

And the row that gives all of the above their meaning: the **naive** forecast
that simply repeats the most recent price.""")

code("""baseline = naive_last_value_forecast(data["X_test"], data["y_test"], data["scaler"])
lstm_metrics = evaluate_model(lstm_model, data["X_test"], data["y_test"], data["scaler"])
gru_metrics = evaluate_model(gru_model, data["X_test"], data["y_test"], data["scaler"])

comparison = pd.DataFrame([
    {"Model": "Naive (repeat last price)", **{k: baseline[k] for k in
        ("rmse", "mae", "mape_pct", "directional_accuracy_pct")}, "Train time (s)": 0.0},
    {"Model": "LSTM", **{k: lstm_metrics[k] for k in
        ("rmse", "mae", "mape_pct", "directional_accuracy_pct")}, "Train time (s)": lstm_train_time},
    {"Model": "GRU", **{k: gru_metrics[k] for k in
        ("rmse", "mae", "mape_pct", "directional_accuracy_pct")}, "Train time (s)": gru_train_time},
]).round(2)
comparison""")

md("""## 6. LSTM vs GRU — Visual Comparison

Actual vs. predicted price over the test period for both models, then the
training loss curves (log scale) to see how quickly each one converged.""")

code("""plt.figure(figsize=(11, 5))
plt.plot(data["test_dates"], lstm_metrics["y_true"], label="Actual", color="black", linewidth=1.2)
plt.plot(data["test_dates"], lstm_metrics["y_pred"], label="LSTM predicted", alpha=0.85)
plt.plot(data["test_dates"], gru_metrics["y_pred"], label="GRU predicted", alpha=0.85)
plt.plot(data["test_dates"], baseline["y_pred"], label="Naive (last price)",
         alpha=0.7, linestyle="--", linewidth=1)
plt.title("Actual vs Predicted Close Price (test period)")
plt.xlabel("Date")
plt.ylabel("Price ($)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()""")

code("""plt.figure(figsize=(10, 4))
plt.plot(lstm_history, label="LSTM training loss")
plt.plot(gru_history, label="GRU training loss")
plt.yscale("log")
plt.title("Training loss (MSE, scaled space)")
plt.xlabel("Epoch")
plt.ylabel("MSE loss (log scale)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()""")

md("""## 7. Hyperparameter sweep

`tune.py` sweeps the three usual first levers — lookback window, hidden size and
dropout — and writes `results/tuning.json`. Run it from the project root:

```bash
python tune.py
```

On this dataset a 20-day lookback with 50 hidden units and no dropout was the
best cell in the grid for *both* architectures, which is why those are the
defaults in `src/config.py`. Widening the hidden layer helped consistently;
dropout made things worse at every setting tried, which is what you would
expect from a model that is underfitting rather than overfitting.""")

md("""## 8. Discussion

Write up the numbers from your own run here — they shift slightly between runs,
since the weights are randomly initialized. The comparisons worth making:

1. **LSTM vs GRU.** Which had the lower test RMSE, and which trained faster?
   GRU has roughly three-quarters of the LSTM's parameters (three gates instead
   of four), so it is usually the quicker of the two.
2. **Both vs the naive baseline.** This is the honest test. On absolute price
   levels the naive forecast is very hard to beat, because day-to-day changes
   are small compared with the price itself — so a model that merely learns
   "tomorrow ≈ today" already scores a low RMSE, and one that does anything
   *else* tends to score worse.
3. **Directional accuracy.** Near 50% means the model has no real signal about
   which way the price will move, whatever its RMSE says.

## 9. Reflection & Next Steps

Predicting prices from price history alone is a genuinely hard problem — public
markets are close to efficient, and short-horizon moves are dominated by
information a price-only model never sees. Read these results as an exercise in
applying RNNs to sequence regression and in evaluating a forecast honestly, not
as a trading signal. For a critical perspective on where ML claims outrun the
evidence, see *AI Snake Oil* by Narayanan & Kapoor.

Natural extensions:

- **Predict returns instead of price levels.** This sidesteps the extrapolation
  problem entirely — a model trained on prices it has never seen the scale of is
  being asked to do something RNNs are bad at — and it makes beating the naive
  baseline a meaningful bar rather than a nearly impossible one.
- Add input features: trading volume, moving averages, volatility.
- Try a longer training budget or mini-batching instead of full-batch descent.
- Compare against a Transformer-based sequence model.""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3"},
}

with open("notebooks/Stock_Price_Prediction_LSTM_GRU.ipynb", "w") as f:
    nbf.write(nb, f)

print("Notebook written.")
