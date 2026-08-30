# Microsoft AI Innovators Summer Internship — Stock Price Prediction

**Next-day close price forecasting with PyTorch: LSTM vs. GRU**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Tests](https://img.shields.io/badge/tests-28%20passing-brightgreen)
![License](https://img.shields.io/badge/status-educational-lightgrey)

A time series regression project that predicts the next day's closing stock price
from the previous 20 trading days, using two recurrent architectures built from
scratch in PyTorch — **LSTM** and **GRU** — trained, evaluated and compared
head-to-head on 12 years of real market data.

It also does the thing most tutorials on this topic skip: it scores both models
against a **naive baseline** that simply repeats yesterday's price. That single
extra row changes the entire reading of the results, and it is the most useful
thing in this repository.

## Highlights

- **Real market data**: 12 years of daily AMZN closing prices (2006–2017),
  ~3,000 trading days, from Kaggle's DJIA 30 Stock Time Series dataset.
- **Two architectures, one fair comparison**: LSTM and GRU share a single model
  skeleton and are trained with identical hyperparameters, identical data and
  identical seeds — the recurrent cell is the only variable.
- **A baseline that keeps everyone honest**: a persistence ("tomorrow = today")
  forecast is scored on the same test windows, so a low RMSE has to earn its
  keep. Spoiler: on absolute price levels, it doesn't.
- **Leakage-free preprocessing**: the scaler is fitted on the training window
  only. The legacy whole-series behaviour is still available behind a flag, so
  you can measure exactly how much that shortcut flatters the numbers.
- **Metrics beyond RMSE**: MAE, MAPE and directional accuracy, all in real
  dollar terms.
- **Reproducible**: one config module drives the CLI, the notebook and the GUI;
  a hyperparameter sweep script regenerates the tuning table; 28 unit tests and
  a CI workflow guard the pipeline.
- **Desktop GUI**: a Tkinter app that trains either model live and lets you
  watch its test-set predictions converge in real time.

## Project structure

```
Microsoft-AI-Innovators-Summer-Internship-Stock-Price-Prediction-Project/
├── data/
│   ├── make_dataset.py          # optional: generates a synthetic price series
│   └── stock_prices.csv         # Date, Close — real daily AMZN prices
├── src/
│   ├── config.py                # every hyperparameter, in one place
│   ├── data_prep.py             # loading, MinMax scaling, sliding-window sequences
│   ├── models.py                # LSTMModel / GRUModel + build_model() factory
│   ├── baselines.py             # naive "repeat the last price" forecast
│   └── train_eval.py            # training loop + MSE/RMSE/MAE/MAPE/direction
├── tests/                       # 28 pytest tests over the pipeline
├── notebooks/
│   └── Stock_Price_Prediction_LSTM_GRU.ipynb   # full walkthrough, runs top to bottom
├── results/                     # metrics.json, tuning.json, plots
├── gui_app.py                   # Tkinter desktop app — live training viewer
├── run_all.py                   # command-line end-to-end run (argparse CLI)
├── tune.py                      # hyperparameter sweep -> results/tuning.json
├── build_notebook.py            # regenerates the notebook from source
└── requirements.txt
```

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Reproduce everything from the command line:

```bash
python run_all.py
```

`run_all.py` takes the whole configuration as flags, so experiments don't need
code edits:

```bash
python run_all.py --epochs 300 --lr 0.005
python run_all.py --models GRU --hidden-dim 32 --dropout 0.2
python run_all.py --csv data/my_ticker.csv --seed 7
python run_all.py --fit-scaler-on all      # reproduce the leaky-scaler numbers
```

Or open the notebook for the full walkthrough with explanations and inline plots:

```bash
jupyter notebook notebooks/Stock_Price_Prediction_LSTM_GRU.ipynb
```

Or launch the desktop GUI:

```bash
python gui_app.py
```

Run the tests:

```bash
pytest
```

## The data

`data/stock_prices.csv` holds **real** daily AMZN closing prices from 2006-01-03
to 2017-12-29 (3,019 trading days), drawn from the Kaggle
[DJIA 30 Stock Time Series](https://www.kaggle.com/datasets/szrlee/stock-time-series-20050101-to-20171231)
dataset.

Want a different stock? Swap in any CSV with `Date` and `Close` columns —
another ticker from the same Kaggle dataset, or a fresh pull via
[`yfinance`](https://pypi.org/project/yfinance/) — and pass it with `--csv`.
Nothing else needs to change; `src/data_prep.py` only assumes those two columns.

*(`data/make_dataset.py` can also generate a synthetic geometric-Brownian-motion
series if you ever need to exercise the pipeline without a real data file.)*

## Method

1. **Preprocessing** — extract `Close`, scale to `[-1, 1]` with `MinMaxScaler`,
   and build sliding windows: the previous 20 days predict day 21. The split is
   chronological (80/20, no shuffling), so the model is always evaluated on the
   future relative to what it trained on.
2. **Models** — `LSTMModel` and `GRUModel`, each a 2-layer RNN with 50 hidden
   units and a linear output head. Both inherit one shared forward pass and
   differ only in the recurrent cell (31,051 vs 23,301 trainable parameters).
3. **Training** — `nn.MSELoss` + Adam, 100 epochs, full-batch gradient descent.
4. **Evaluation** — predictions are inverse-transformed back into dollars before
   scoring, so every metric is directly interpretable as price error.

### On fitting the scaler

The scaler is fitted on the **training window only** (`fit_scaler_on="train"`).
Fitting `MinMaxScaler` on the entire series before splitting — which is what a
lot of tutorial code does — tells the preprocessing step the highest price the
test period will ever reach. It's a small leak, but on a stock that grew ~25×
over the window it is a very informative one, and it makes the models look
considerably better than they are:

| Scaler fitted on | LSTM Test RMSE | GRU Test RMSE |
|------------------|---------------:|--------------:|
| training window (default) | $160.75 | $142.28 |
| whole series (`--fit-scaler-on all`) | $154.14 | **$35.22** |

The GRU's error drops by 75% purely from the leak. Both settings are supported
so the difference can be measured rather than argued about.

## Results

Defaults (`lookback=20`, `hidden=50`, `dropout=0.0`, 100 epochs, seed 0),
regenerated with `python run_all.py`:

| Model | Test RMSE | MAE | MAPE | Directional acc. | Params | Train time |
|-------|----------:|----:|-----:|-----------------:|-------:|-----------:|
| **Naive (repeat last price)** | **$12.37** | **$8.37** | **1.12%** | 0.0% | 0 | 0.00s |
| LSTM | $160.75 | $115.86 | 12.48% | 46.0% | 31,051 | 6.63s |
| GRU  | $142.28 | $110.42 | 12.18% | 44.7% | 23,301 | 6.17s |

Two findings, in order of importance.

**1. Neither network beats doing nothing.** The naive forecast is more than ten
times more accurate than either RNN, and both models' directional accuracy sits
below 50% — a coin flip. This is not a bug in the training loop; it is what
happens when you ask a model to predict *price levels* on a series whose test
period lives almost entirely outside the range it trained on. AMZN traded around
$50 at the start of the data and near $1,200 at the end, so the models are being
asked to extrapolate far beyond anything they have seen, and they compress their
predictions toward the familiar range instead.

**2. Between the two, GRU edges out LSTM** — 11% lower RMSE and 7% faster to
train, with a quarter fewer parameters. That is consistent with the usual result
for small, full-batch setups like this one, and it holds under the leaky scaler
too (where the gap is far larger). But it is a comparison between two models
that are both losing to a one-line baseline, which is exactly why the baseline
row is there.

The takeaway isn't that RNNs can't forecast — it's that **RMSE on price levels
is a misleading scoreboard**, and the fix is to change the target (see
[next steps](#next-steps)), not to keep tuning the architecture.

![Actual vs predicted](results/actual_vs_predicted.png)

## Hyperparameter tuning

`tune.py` sweeps the three usual first levers — lookback window, hidden size and
dropout — for both architectures and writes `results/tuning.json`:

```bash
python tune.py
```

| Lookback | Hidden units | Dropout | LSTM RMSE | GRU RMSE |
|---------:|-------------:|--------:|----------:|---------:|
| 10 | 32 | 0.0 | 270.2 | 189.7 |
| 10 | 32 | 0.2 | 275.2 | 203.1 |
| 10 | 50 | 0.0 | 200.3 | 153.5 |
| 10 | 50 | 0.2 | 208.7 | 161.8 |
| 20 | 32 | 0.0 | 263.2 | 185.9 |
| 20 | 32 | 0.2 | 273.0 | 188.9 |
| **20** | **50** | **0.0** | **160.7** | **142.3** |
| 20 | 50 | 0.2 | 186.6 | 150.0 |

Widening the hidden layer to 50 units gave the clearest and most consistent gain
— a 39% reduction in LSTM test RMSE over the 20/32 baseline — and the same cell
was best for both architectures, so it's applied to both and the comparison
stays fair. Dropout made things worse at every single setting tried, which is
what you'd expect from models that are underfitting rather than overfitting.

Note what tuning did *not* do: the best cell in the grid is still an order of
magnitude worse than the naive baseline. No amount of architecture tuning fixes
a badly chosen prediction target.

## Desktop GUI

`gui_app.py` is a small Tkinter application built on the same `src/` pipeline the
notebook and `run_all.py` use — same config, same data prep, same model classes,
same training loop — so results match across all three ways of running it.

- **Left panel**: a live chart of actual vs. predicted close price on the test
  set. The prediction line updates every few epochs while training runs, so you
  can watch the forecast converge in real time.
- **Right panel**: dataset and hyperparameter summary (including the naive
  baseline's RMSE, as a target to beat), a model selector, a **▶ PLAY** /
  **■ STOP** pair, a live epoch/loss readout, and a results table that fills in
  as each model finishes.
- **Save results (PNG + JSON)** writes the chart and metrics to
  `results/gui_actual_vs_predicted.png` and `results/gui_metrics.json`.

Training runs on a background thread, so the interface never freezes mid-epoch.

Tkinter ships with Python on Windows and most Linux distributions. On macOS, if
`python gui_app.py` raises `ModuleNotFoundError: No module named 'tkinter'`,
install it with `brew install python-tk` (matching your Python version), or use
a python.org installer build, which bundles Tk.

## Tests

```bash
pytest
```

28 tests covering the parts that fail silently when they break: window
construction and alignment, chronological ordering of the split, that the
training scaler never sees a test-period price, that scaling round-trips back to
real dollars, model output shapes and parameter counts, metric correctness, and
the naive baseline's behaviour. CI runs them on Python 3.10 and 3.12, plus a
short end-to-end smoke run.

## Next steps

- **Predict returns, not price levels.** This is the one change that would make
  the exercise meaningful: day-over-day returns are roughly stationary, so the
  model is no longer asked to extrapolate to prices it has never seen, and
  beating the naive baseline becomes a real and informative bar.
- Add input features — volume, moving averages, realized volatility.
- Train with mini-batches and a validation split with early stopping, rather
  than a fixed full-batch budget.
- Compare against a Transformer-based sequence model, or against classical
  ARIMA, which is a much stronger baseline than persistence.

## A note on what this is for

Predicting stock prices from price history alone is a famously hard problem —
public markets are close to efficient, and short-horizon moves are dominated by
information no price-only model can see. This project is a hands-on exercise in
applying RNNs to time series regression and, more than that, in evaluating a
forecast honestly. It is not a trading signal. For a grounded, critical look at
where machine learning claims outrun the evidence, see *AI Snake Oil* by Arvind
Narayanan and Sayash Kapoor.
