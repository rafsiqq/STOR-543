# builtin

# external
import torch
from torch import Tensor, nn

# internal
from src.game.constants import MODEL_IN_DIM
from src.game.models.specification import validate_backbone


ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


class FeedforwardBackbone(nn.Module):
    def __init__(self, settings: dict, *, device=None, dtype=torch.float32):
        super().__init__()
        settings = validate_backbone("feedforward", settings)
        if not dtype.is_floating_point:
            raise ValueError("Model parameters require a floating-point dtype")
        widths = [MODEL_IN_DIM, *settings["hidden_dims"]]
        layers = []
        for incoming, outgoing in zip(widths, widths[1:]):
            layers.extend((
                nn.Linear(incoming, outgoing, device=device, dtype=dtype),
                ACTIVATIONS[settings["activation"]](),
            ))
        self.layers = nn.Sequential(*layers)
        self.output_dim = widths[-1]

    def forward(self, observations: Tensor) -> Tensor:
        if observations.ndim != 2 or observations.shape[1] != MODEL_IN_DIM:
            raise ValueError(f"Expected observations shaped [batch, {MODEL_IN_DIM}]")
        return self.layers(observations)
