"""Tests for the model definitions and the LSTM/GRU factory."""
import pytest
import torch

from src.models import GRUModel, LSTMModel, build_model, count_parameters


@pytest.mark.parametrize("model_cls", [LSTMModel, GRUModel])
def test_forward_maps_a_window_to_one_price(model_cls):
    model = model_cls(input_dim=1, hidden_dim=8, num_layers=2)
    x = torch.randn(4, 20, 1)  # (batch, lookback, features)

    out = model(x)

    assert out.shape == (4, 1)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("model_cls", [LSTMModel, GRUModel])
def test_batch_size_is_not_baked_in(model_cls):
    """The hidden state is built from the input, so any batch size works."""
    model = model_cls(hidden_dim=8, num_layers=1)

    assert model(torch.randn(1, 20, 1)).shape == (1, 1)
    assert model(torch.randn(37, 20, 1)).shape == (37, 1)


def test_build_model_is_case_insensitive():
    assert isinstance(build_model("lstm", hidden_dim=8), LSTMModel)
    assert isinstance(build_model("GRU", hidden_dim=8), GRUModel)


def test_build_model_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown model"):
        build_model("transformer")


def test_gru_is_smaller_than_lstm_at_equal_size():
    """A GRU cell has 3 gates' worth of weights against the LSTM's 4."""
    lstm = build_model("LSTM", hidden_dim=32, num_layers=2)
    gru = build_model("GRU", hidden_dim=32, num_layers=2)

    assert count_parameters(gru) < count_parameters(lstm)


@pytest.mark.parametrize("model_cls", [LSTMModel, GRUModel])
def test_a_training_step_changes_the_weights(model_cls):
    model = model_cls(hidden_dim=8, num_layers=1)
    before = model.fc.weight.detach().clone()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = torch.nn.MSELoss()(model(torch.randn(8, 10, 1)), torch.randn(8, 1))
    loss.backward()
    optimizer.step()

    assert not torch.allclose(before, model.fc.weight)
