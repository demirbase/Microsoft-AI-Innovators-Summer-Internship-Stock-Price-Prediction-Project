"""
Small, deliberate hyperparameter sweep over the three usual first levers:
lookback window, hidden size, and dropout.

The README quotes a tuning table; this script is what produces it, so the
numbers there can be regenerated rather than taken on trust.

    python tune.py                    # default grid, both architectures
    python tune.py --models LSTM      # LSTM only
    python tune.py --epochs 50        # faster, coarser sweep
"""
import argparse
import itertools
import json
import os

import torch

from src.baselines import naive_last_value_forecast
from src.config import Config
from src.data_prep import prepare_data
from src.models import build_model
from src.train_eval import train_model, evaluate_model

LOOKBACKS = [10, 20]
HIDDEN_DIMS = [32, 50]
DROPOUTS = [0.0, 0.2]


def parse_args():
    d = Config()
    p = argparse.ArgumentParser(description="Hyperparameter sweep for the LSTM/GRU comparison.")
    p.add_argument("--csv", default=d.csv_path)
    p.add_argument("--models", nargs="+", default=["LSTM", "GRU"], choices=["LSTM", "GRU"])
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--fit-scaler-on", choices=["train", "all"], default=d.fit_scaler_on)
    p.add_argument("--results-dir", default="results")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)

    rows = []
    # Data prep only depends on the lookback, so cache it per lookback value
    # instead of rebuilding the windows for every single grid point.
    for lookback in LOOKBACKS:
        data = prepare_data(
            args.csv, lookback=lookback, train_frac=Config().train_frac,
            fit_scaler_on=args.fit_scaler_on,
        )
        naive = naive_last_value_forecast(data["X_test"], data["y_test"], data["scaler"])
        rows.append({"model": "Naive", "lookback": lookback, "hidden": None,
                     "dropout": None, "rmse": naive["rmse"], "mae": naive["mae"]})

        for name, hidden, dropout in itertools.product(args.models, HIDDEN_DIMS, DROPOUTS):
            torch.manual_seed(args.seed)
            model = build_model(name, hidden_dim=hidden, num_layers=Config().num_layers, dropout=dropout)
            train_model(model, data["X_train"], data["y_train"],
                        num_epochs=args.epochs, lr=args.lr, print_every=0)
            m = evaluate_model(model, data["X_test"], data["y_test"], data["scaler"])
            rows.append({"model": name, "lookback": lookback, "hidden": hidden,
                         "dropout": dropout, "rmse": m["rmse"], "mae": m["mae"]})
            print(f"{name} lookback={lookback} hidden={hidden} dropout={dropout} "
                  f"-> RMSE {m['rmse']:.2f}")

    out = os.path.join(args.results_dir, "tuning.json")
    with open(out, "w") as f:
        json.dump({"epochs": args.epochs, "lr": args.lr, "seed": args.seed,
                   "fit_scaler_on": args.fit_scaler_on, "rows": rows}, f, indent=2)
    print(f"\nSaved {out}")

    # Markdown table, ready to paste into the README
    for name in args.models:
        subset = [r for r in rows if r["model"] == name]
        best = min(subset, key=lambda r: r["rmse"])
        print(f"\n### {name}\n")
        print("| Lookback | Hidden units | Dropout | Test RMSE |")
        print("|---------:|-------------:|--------:|----------:|")
        for r in sorted(subset, key=lambda r: (r["lookback"], r["hidden"], r["dropout"])):
            mark = " (best)" if r is best else ""
            print(f"| {r['lookback']} | {r['hidden']} | {r['dropout']} | {r['rmse']:.1f}{mark} |")


if __name__ == "__main__":
    main()
