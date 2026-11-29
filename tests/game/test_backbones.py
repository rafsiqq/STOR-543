# builtin

# external
import pytest
import torch

# internal
from src.game.constants import MODEL_IN_DIM
from src.game.models.feedforward import FeedforwardBackbone


def test_feedforward_features_and_gradients():
    backbone = FeedforwardBackbone({"hidden_dims": [12, 7], "activation": "tanh"}, dtype=torch.float64)
    observations = torch.randn(3, MODEL_IN_DIM, dtype=torch.float64, requires_grad=True)
    features = backbone(observations)
    assert features.shape == (3, 7)
    assert features.dtype == torch.float64
    features.square().sum().backward()
    assert observations.grad.abs().sum() > 0
    assert all(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in backbone.parameters())


def test_feedforward_rejects_bad_inputs():
    settings = {"hidden_dims": [4], "activation": "relu"}
    with pytest.raises(ValueError, match="floating"):
        FeedforwardBackbone(settings, dtype=torch.int64)
    backbone = FeedforwardBackbone(settings)
    with pytest.raises(ValueError, match="observations"):
        backbone(torch.zeros(MODEL_IN_DIM))
