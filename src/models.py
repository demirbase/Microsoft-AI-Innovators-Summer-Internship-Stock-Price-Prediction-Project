"""LSTM and GRU regression models for one-step-ahead time series forecasting.

Both models are deliberately identical apart from the recurrent cell itself:
same input/output shapes, same depth, same head. That is what makes the
LSTM-vs-GRU comparison in run_all.py a fair one -- the only variable is the
gating mechanism.
"""
import torch
import torch.nn as nn


class _RecurrentRegressor(nn.Module):
    """Shared skeleton: run an RNN over the window, read the last hidden state.

    Subclasses only supply the recurrent layer type (nn.LSTM / nn.GRU); the
    input handling, the linear head and the forward pass are shared, so the two
    architectures cannot accidentally drift apart.
    """

    rnn_cls = None  # set by subclasses

    def __init__(self, input_dim=1, hidden_dim=32, num_layers=2, output_dim=1, dropout=0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        # dropout is applied between stacked layers (only has an effect when
        # num_layers > 1), matching the "20% dropout after each RNN layer"
        # variant explored in the tuning sweep
        self.rnn = self.rnn_cls(
            input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def _initial_state(self, batch_size, device):
        """Zero hidden state. LSTM overrides this to also return a cell state."""
        return torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)

    def forward(self, x):
        state = self._initial_state(x.size(0), x.device)
        out, _ = self.rnn(x, state)
        # take the last time step's hidden state and map it to a price prediction
        return self.fc(out[:, -1, :])


class LSTMModel(_RecurrentRegressor):
    rnn_cls = nn.LSTM

    def _initial_state(self, batch_size, device):
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        return (h0, c0)


class GRUModel(_RecurrentRegressor):
    rnn_cls = nn.GRU


MODEL_REGISTRY = {"LSTM": LSTMModel, "GRU": GRUModel}


def build_model(name: str, hidden_dim=32, num_layers=2, dropout=0.0, input_dim=1, output_dim=1):
    """Look a model up by name ('LSTM' / 'GRU') and construct it."""
    try:
        model_cls = MODEL_REGISTRY[name.upper()]
    except KeyError:
        raise ValueError(
            f"unknown model {name!r}; expected one of {sorted(MODEL_REGISTRY)}"
        ) from None
    return model_cls(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        output_dim=output_dim,
        dropout=dropout,
    )


def count_parameters(model: nn.Module) -> int:
    """Trainable parameter count -- handy when comparing LSTM against GRU,
    since a GRU cell has roughly 3/4 of an LSTM cell's weights."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
