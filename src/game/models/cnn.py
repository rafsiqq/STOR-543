# builtin

# external
import torch
from torch import Tensor, nn

# internal
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM
from src.game.models.feedforward import ACTIVATIONS
from src.game.models.specification import validate_backbone


class CNNBackbone(nn.Module):
    def __init__(self, settings: dict, *, device=None, dtype=torch.float32):
        super().__init__()
        settings = validate_backbone("cnn", settings)
        if not dtype.is_floating_point:
            raise ValueError("Model parameters require a floating-point dtype")
        channels = [4, *settings["channels"]]
        kernel = settings["kernel_size"]
        layers = []
        for incoming, outgoing in zip(channels, channels[1:]):
            layers.extend((
                nn.Conv2d(incoming, outgoing, kernel, padding=kernel // 2, device=device, dtype=dtype),
                ACTIVATIONS[settings["activation"]](),
            ))
        self.layers = nn.Sequential(*layers)
        self.output_dim = channels[-1]

    def forward(self, observations: Tensor) -> Tensor:
        if observations.ndim != 2 or observations.shape[1] != MODEL_IN_DIM:
            raise ValueError(f"Expected observations shaped [batch, {MODEL_IN_DIM}]")
        batch = observations.shape[0]
        cells = BOARD_SIZE ** 2
        board = observations[:, :2 * cells].reshape(batch, 2, BOARD_SIZE, BOARD_SIZE)
        flags = observations[:, 2 * cells:].reshape(batch, 2, 1, 1).expand(-1, -1, BOARD_SIZE, BOARD_SIZE)
        return self.layers(torch.cat((board, flags), dim=1))
