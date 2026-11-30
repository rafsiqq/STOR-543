# builtin

# external
import pytest
import torch

# internal
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM
from src.game.models.roles import ActionValueModel, PolicyModel, ValueModel


@pytest.mark.parametrize("family,settings", [
    ("cnn", {"channels": [4], "kernel_size": 3, "activation": "relu"}),
    ("feedforward", {"hidden_dims": [8], "activation": "tanh"}),
    ("resnet", {"channels": 4, "blocks": 1}),
])
@pytest.mark.parametrize("model_type", [ValueModel, ActionValueModel, PolicyModel])
@pytest.mark.parametrize("batch", [1, 3])
def test_role_shapes_and_backbone_gradients(family, settings, model_type, batch):
    model = model_type(family, settings, dtype=torch.float64)
    output = model(torch.randn(batch, MODEL_IN_DIM, dtype=torch.float64))
    assert output.shape == ((batch,) if model_type is ValueModel else (batch, BOARD_SIZE ** 2))
    assert output.dtype == torch.float64
    output.square().sum().backward()
    assert any(parameter.grad.abs().sum() > 0 for parameter in model.backbone.parameters())
    assert all(parameter.grad is not None for parameter in model.parameters())


@pytest.mark.parametrize("model_type", [ActionValueModel, PolicyModel])
def test_cnn_role_preserves_action_order(model_type):
    model = model_type("cnn", {"channels": [1], "kernel_size": 3, "activation": "relu"})
    convolution = model.backbone.layers[0]
    with torch.no_grad():
        convolution.weight.zero_()
        convolution.bias.zero_()
        convolution.weight[0, 0, 1, 1] = 1
        model.head[0].weight.fill_(1)
        model.head[0].bias.zero_()
    observations = torch.zeros(1, MODEL_IN_DIM)
    index = 4 * BOARD_SIZE + 7
    observations[0, index] = 1
    output = model(observations)
    assert output[0].argmax().item() == index
    assert output[0, index] == 1
