"""
End-to-end run: prepare data, train LSTM and GRU, score them against a naive
persistence baseline, and save plots + a results table. Mirrors what the
notebook does, and is the quickest way to reproduce the numbers in the README.

Examples
--------
    python run_all.py                       # defaults from src/config.py
    python run_all.py --epochs 300 --lr 0.005
    python run_all.py --models GRU --hidden-dim 32 --dropout 0.2
    python run_all.py --csv data/my_ticker.csv --seed 7
"""
import argparse
import json
import os

import matplotlib
import torch

from src.baselines import naive_last_value_forecast
from src.config import Config
from src.data_prep import prepare_data
from src.models import build_model, count_parameters
from src.train_eval import train_model, evaluate_model

matplotlib.use("Agg")  # headless-safe: run_all.py only writes files
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_DIR = "results"


def parse_args() -> tuple:
    d = Config()
    p = argparse.ArgumentParser(
        description="Train and compare LSTM vs GRU next-day close price models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--csv", default=d.csv_path, help="CSV with Date and Close columns")
    p.add_argument("--lookback", type=int, default=d.lookback, help="days of history per prediction")
    p.add_argument("--train-frac", type=float, default=d.train_frac, help="chronological train split")
    p.add_argument("--fit-scaler-on", choices=["train", "all"], default=d.fit_scaler_on,
                   help="'train' avoids leaking test-period range into the scaler")
    p.add_argument("--hidden-dim", type=int, default=d.hidden_dim, help="RNN hidden units")
    p.add_argument("--num-layers", type=int, default=d.num_layers, help="stacked RNN layers")
    p.add_argument("--dropout", type=float, default=d.dropout, help="dropout between stacked layers")
    p.add_argument("--epochs", type=int, default=d.epochs, help="full-batch training epochs")
    p.add_argument("--lr", type=float, default=d.lr, help="Adam learning rate")
    p.add_argument("--seed", type=int, default=d.seed, help="torch random seed")
    p.add_argument("--models", nargs="+", default=["LSTM", "GRU"], choices=["LSTM", "GRU"],
                   help="which architectures to train")
    p.add_argument("--results-dir", default=RESULTS_DIR, help="where plots and metrics are written")
    args = p.parse_args()

    cfg = Config(
        csv_path=args.csv,
        lookback=args.lookback,
        train_frac=args.train_frac,
        fit_scaler_on=args.fit_scaler_on,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
    )
    return cfg, args


def main():
    cfg, args = parse_args()
    torch.manual_seed(cfg.seed)
    os.makedirs(args.results_dir, exist_ok=True)

    print(f"Config: {cfg.summary()}")
    data = prepare_data(
        cfg.csv_path,
        lookback=cfg.lookback,
        train_frac=cfg.train_frac,
        fit_scaler_on=cfg.fit_scaler_on,
    )
    print(f"Train sequences: {tuple(data['X_train'].shape)}, Test sequences: {tuple(data['X_test'].shape)}")
    print(f"Test period: {str(data['test_dates'][0])[:10]} -> {str(data['test_dates'][-1])[:10]}")

    results = {}

    # ---- Naive baseline: predict today's price for tomorrow ----
    baseline = naive_last_value_forecast(data["X_test"], data["y_test"], data["scaler"])
    results["Naive"] = {**{k: v for k, v in baseline.items() if k not in ("y_pred", "y_true")},
                        "train_time_sec": 0.0, "params": 0}
    print(f"\nNaive (repeat last price) -> Test RMSE: {baseline['rmse']:.4f}")

    # ---- Neural models ----
    for name in args.models:
        print(f"\n=== Training {name} ===")
        torch.manual_seed(cfg.seed)  # same init budget for every architecture
        model = build_model(name, hidden_dim=cfg.hidden_dim, num_layers=cfg.num_layers, dropout=cfg.dropout)
        history, train_time = train_model(
            model, data["X_train"], data["y_train"], num_epochs=cfg.epochs, lr=cfg.lr
        )
        metrics = evaluate_model(model, data["X_test"], data["y_test"], data["scaler"])
        results[name] = {
            **{k: v for k, v in metrics.items() if k not in ("y_pred", "y_true", "last_observed")},
            "train_time_sec": train_time,
            "params": count_parameters(model),
            "y_pred": metrics["y_pred"],
            "y_true": metrics["y_true"],
            "history": history,
        }
        print(
            f"{name} -> Test MSE: {metrics['mse']:.4f} | RMSE: {metrics['rmse']:.4f} | "
            f"MAE: {metrics['mae']:.4f} | MAPE: {metrics['mape_pct']:.2f}% | "
            f"Train time: {train_time:.2f}s"
        )

    # ---- Comparison table ----
    print("\n=== Comparison (test set, real price units) ===")
    header = f"{'Model':7s} {'RMSE':>10s} {'MAE':>10s} {'MAPE %':>9s} {'Dir. acc %':>11s} {'Time (s)':>9s}"
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        print(
            f"{name:7s} {r['rmse']:10.2f} {r['mae']:10.2f} {r['mape_pct']:9.2f} "
            f"{r.get('directional_accuracy_pct', float('nan')):11.1f} {r['train_time_sec']:9.2f}"
        )

    trained = [n for n in results if n != "Naive"]
    if trained:
        winner = min(trained, key=lambda k: results[k]["rmse"])
        print(f"\nLower test RMSE among trained models: {winner}")
        if results[winner]["rmse"] > results["Naive"]["rmse"]:
            print("Note: the naive baseline still wins -- the models are not beating a random walk here.")

    metrics_path = os.path.join(args.results_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "config": cfg.as_dict(),
                "results": {
                    k: {kk: vv for kk, vv in v.items() if kk not in ("y_pred", "y_true", "history")}
                    for k, v in results.items()
                },
            },
            f, indent=2,
        )
    print(f"Saved {metrics_path}")

    # ---- Plots ----
    dates = data["test_dates"]

    plt.figure(figsize=(11, 5))
    first = trained[0] if trained else "Naive"
    plt.plot(dates, results[first]["y_true"], label="Actual", color="black", linewidth=1.2)
    for name in trained:
        plt.plot(dates, results[name]["y_pred"], label=f"{name} predicted", alpha=0.85)
    plt.title("Actual vs Predicted Close Price (test period)")
    plt.xlabel("Date")
    plt.ylabel("Price ($)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    pred_path = os.path.join(args.results_dir, "actual_vs_predicted.png")
    plt.savefig(pred_path, dpi=150)
    print(f"Saved {pred_path}")

    if trained:
        plt.figure(figsize=(10, 4))
        for name in trained:
            plt.plot(results[name]["history"], label=f"{name} training loss")
        plt.title("Training loss (MSE, scaled space)")
        plt.xlabel("Epoch")
        plt.ylabel("MSE loss")
        plt.yscale("log")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        loss_path = os.path.join(args.results_dir, "training_loss.png")
        plt.savefig(loss_path, dpi=150)
        print(f"Saved {loss_path}")


if __name__ == "__main__":
    main()
