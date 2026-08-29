"""Training loop and evaluation helpers shared by LSTM and GRU."""
import time
import numpy as np
import torch
import torch.nn as nn


def train_model(model, X_train, y_train, num_epochs=100, lr=0.01, print_every=10, on_epoch=None, should_stop=None):
    """
    Full-batch training loop: MSE loss + Adam, one gradient step per epoch.

    on_epoch: optional callback(epoch, num_epochs, loss_value) called after every
        epoch. Used by the GUI (gui_app.py) to stream live progress to the
        interface without changing how the CLI/notebook call this function.
    should_stop: optional zero-arg callable; if it returns True, training stops
        early after the current epoch (used by the GUI's Stop button).
    """
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    start = time.time()
    for epoch in range(1, num_epochs + 1):
        model.train()
        optimizer.zero_grad()
        y_pred = model(X_train)
        loss = criterion(y_pred, y_train)
        loss.backward()
        optimizer.step()
        history.append(loss.item())
        if print_every and (epoch % print_every == 0 or epoch == 1):
            print(f"Epoch {epoch:4d}/{num_epochs} | training MSE loss: {loss.item():.6f}")
        if on_epoch is not None:
            on_epoch(epoch, num_epochs, loss.item())
        if should_stop is not None and should_stop():
            print(f"Training stopped early at epoch {epoch}/{num_epochs}")
            break
    train_time = time.time() - start
    print(f"Training finished in {train_time:.2f}s")
    return history, train_time


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, last_observed=None) -> dict:
    """
    Score predictions in real price units.

    MSE/RMSE are the headline numbers the project has always reported; MAE and
    MAPE are added because squared error on a series whose price grows tenfold
    is dominated by the most expensive days, and MAPE puts the error on a scale
    that is comparable across periods.

    last_observed: the final price of each input window (i.e. what a
        "tomorrow looks like today" forecast would predict). When supplied,
        directional accuracy -- how often the model gets the *direction* of the
        next move right -- is reported too, which is the part that actually
        matters if a forecast is ever meant to inform a decision.
    """
    y_true = np.asarray(y_true, dtype=float).flatten()
    y_pred = np.asarray(y_pred, dtype=float).flatten()

    errors = y_pred - y_true
    mse = float(np.mean(errors ** 2))
    metrics = {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(errors))),
        "mape_pct": float(np.mean(np.abs(errors / y_true)) * 100.0),
    }

    if last_observed is not None:
        last_observed = np.asarray(last_observed, dtype=float).flatten()
        actual_move = y_true - last_observed
        predicted_move = y_pred - last_observed
        # ignore flat days, where there is no direction to get right
        moved = actual_move != 0
        if moved.any():
            correct = np.sign(actual_move[moved]) == np.sign(predicted_move[moved])
            metrics["directional_accuracy_pct"] = float(correct.mean() * 100.0)

    return metrics


def evaluate_model(model, X_test, y_test, scaler):
    """Run the model on the held-out window and score it in real price units."""
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_test)

    # invert the [-1, 1] scaling back to real price units
    # (.detach().cpu() so this also works for a model trained on GPU/MPS)
    y_pred = scaler.inverse_transform(y_pred_scaled.detach().cpu().numpy())
    y_true = scaler.inverse_transform(y_test.detach().cpu().numpy())

    # last time step of each input window == the most recent known price
    last_observed = scaler.inverse_transform(X_test[:, -1, :].detach().cpu().numpy())

    metrics = regression_metrics(y_true, y_pred, last_observed=last_observed)
    metrics.update(
        {
            "y_pred": y_pred.flatten(),
            "y_true": y_true.flatten(),
            "last_observed": last_observed.flatten(),
        }
    )
    return metrics
