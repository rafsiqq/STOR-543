# builtin

# external
import pytest
import torch

# internal
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM
from src.game.models.resnet_backbone import ResNetBackbone


@pytest.mark.parametrize("channels", [3, 8])
def test_resnet_shape_dtype_and_gradients(channels):
    model = ResNetBackbone({"channels": channels, "blocks": 2}, dtype=torch.float64)
    observations = torch.randn(1, MODEL_IN_DIM, dtype=torch.float64, requires_grad=True)
    output = model(observations)
    assert output.shape == (1, channels, BOARD_SIZE, BOARD_SIZE)
    assert output.dtype == torch.float64
    output.square().mean().backward()
    assert observations.grad.abs().sum() > 0
    assert model.stem[0].weight.grad.abs().sum() > 0
    assert model.blocks[0].first.weight.grad.abs().sum() > 0


def test_residual_skip_preserves_positive_features():
    block = ResNetBackbone({"channels": 4, "blocks": 1}).blocks[0]
    with torch.no_grad():
        block.second.weight.zero_()
        block.second.bias.zero_()
    features = torch.rand(1, 4, BOARD_SIZE, BOARD_SIZE, requires_grad=True)
    torch.testing.assert_close(block(features), features)
    block(features).sum().backward()
    torch.testing.assert_close(features.grad, torch.ones_like(features))


@pytest.mark.parametrize("settings", [
    {"channels": 0, "blocks": 1}, {"channels": 4, "blocks": True},
    {"channels": 4}, {"channels": 4, "blocks": 1, "extra": 1},
])
def test_resnet_invalid_settings(settings):
    with pytest.raises(ValueError):
        ResNetBackbone(settings)


def test_resnet_invalid_dtype_and_input():
    with pytest.raises(ValueError, match="floating"):
        ResNetBackbone({"channels": 4, "blocks": 1}, dtype=torch.int64)
    with pytest.raises(ValueError, match="observations"):
        ResNetBackbone({"channels": 4, "blocks": 1})(torch.zeros(1, 2))
