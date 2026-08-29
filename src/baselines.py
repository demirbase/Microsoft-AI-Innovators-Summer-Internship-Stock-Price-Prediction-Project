"""
Naive reference forecast.

A next-day price model is easy to make *look* accurate: prices barely move from
one day to the next, so simply repeating today's price already scores a low
RMSE. Reporting that number alongside the LSTM and GRU results is the only way
to tell whether the networks have learned anything beyond "tomorrow is like
today" -- it is the yardstick the original comparison was missing.
"""
import numpy as np
import torch

from .train_eval import regression_metrics


def naive_last_value_forecast(X_test, y_test, scaler) -> dict:
    """
    Persistence ("random walk") baseline: predict the last price in the window.

    Uses exactly the same test windows and the same inverse scaling as
    evaluate_model(), so its metrics are directly comparable.
    """
    if isinstance(X_test, torch.Tensor):
        last_observed = X_test[:, -1, :].detach().cpu().numpy()
    else:
        last_observed = np.asarray(X_test)[:, -1, :]

    if isinstance(y_test, torch.Tensor):
        y_test = y_test.detach().cpu().numpy()

    y_pred = scaler.inverse_transform(last_observed)
    y_true = scaler.inverse_transform(np.asarray(y_test))

    metrics = regression_metrics(y_true, y_pred, last_observed=y_pred)
    metrics.update({"y_pred": y_pred.flatten(), "y_true": y_true.flatten()})
    return metrics
