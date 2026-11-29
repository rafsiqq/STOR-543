# builtin

# external
import pytest
import torch

# internal
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM
from src.game.models.cnn import CNNBackbone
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


def test_cnn_planes_spatial_shape_and_gradients():
    backbone = CNNBackbone({"channels": [4], "kernel_size": 3, "activation": "relu"}, dtype=torch.float64)
    convolution = backbone.layers[0]
    with torch.no_grad():
        convolution.weight.zero_()
        convolution.bias.zero_()
        for channel in range(4):
            convolution.weight[channel, channel, 1, 1] = 1
    observations = torch.zeros(2, MODEL_IN_DIM, dtype=torch.float64)
    observations[:, 5] = 1
    observations[:, BOARD_SIZE ** 2 + 7] = 1
    observations[:, -2:] = torch.tensor([0.25, 0.75])
    observations.requires_grad_()
    features = backbone(observations)
    assert features.shape == (2, 4, BOARD_SIZE, BOARD_SIZE)
    assert features.dtype == torch.float64
    assert features[0, 0].flatten()[5] == features[0, 1].flatten()[7] == 1
    assert torch.all(features[:, 2] == 0.25)
    assert torch.all(features[:, 3] == 0.75)
    features.sum().backward()
    assert observations.grad.abs().sum() > 0
    assert convolution.weight.grad.abs().sum() > 0


def test_cnn_rejects_bad_input_and_dtype():
    settings = {"channels": [4], "kernel_size": 3, "activation": "relu"}
    with pytest.raises(ValueError, match="floating"):
        CNNBackbone(settings, dtype=torch.int64)
    with pytest.raises(ValueError, match="observations"):
        CNNBackbone(settings)(torch.zeros(1, MODEL_IN_DIM + 1))
