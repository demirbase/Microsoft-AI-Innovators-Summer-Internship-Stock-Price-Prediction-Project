"""
Single source of truth for the experiment settings.

Previously the same hyperparameters were written out three times (run_all.py,
gui_app.py and the notebook), which made it easy for them to drift apart and
produce "the same" run with different numbers. Everything now reads this
dataclass instead, so the CLI, the GUI and the notebook are guaranteed to be
comparing like with like.
"""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    # --- data ---
    csv_path: str = "data/stock_prices.csv"
    lookback: int = 20          # how many past trading days feed one prediction
    train_frac: float = 0.8     # chronological split, no shuffling
    fit_scaler_on: str = "train"  # "train" (leakage-free) or "all" (legacy)

    # --- model ---
    hidden_dim: int = 50        # 50 beat 32 in the tuning sweep, see README
    num_layers: int = 2
    dropout: float = 0.0        # only active between stacked layers

    # --- training ---
    epochs: int = 100
    lr: float = 0.01
    seed: int = 0

    def as_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        """One-line description used in logs, the GUI header and metrics.json."""
        return (
            f"lookback={self.lookback} hidden={self.hidden_dim} "
            f"layers={self.num_layers} dropout={self.dropout} "
            f"epochs={self.epochs} lr={self.lr} "
            f"scaler_fit={self.fit_scaler_on} seed={self.seed}"
        )


DEFAULT = Config()
