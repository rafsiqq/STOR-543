# builtin

# external
import torch
from torch import Tensor, nn

# internal
from src.game.models.planes import PLANES, board_planes
from src.rl.models import Prediction


class GameConvQModel(nn.Module):
    def __init__(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if not dtype.is_floating_point:
            raise ValueError("Model parameters require a floating-point dtype")
        channels = [PLANES, 32, 32, 32, 32]
        layers = []
        for input_channels, output_channels in zip(channels, channels[1:]):
            layers.extend((
                nn.Conv2d(
                    input_channels, output_channels, kernel_size=3, padding=1,
                    device=device, dtype=dtype,
                ),
                nn.ReLU(),
            ))
        self.trunk = nn.Sequential(*layers)
        self.output = nn.Conv2d(
            32, 1, kernel_size=1, device=device, dtype=dtype
        )

    def forward(self, observations: Tensor) -> Prediction:
        values = self.output(self.trunk(board_planes(observations))).flatten(1)
        return Prediction(action_values=values)
