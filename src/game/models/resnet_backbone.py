# builtin

# external
import torch
from torch import Tensor, nn

# internal
from src.game.models.planes import PLANES, board_planes
from src.game.models.resnet import ResidualBlock
from src.game.models.specification import validate_backbone


class ResNetBackbone(nn.Module):
    def __init__(self, settings: dict, *, device=None, dtype=torch.float32):
        super().__init__()
        settings = validate_backbone("resnet", settings)
        if not dtype.is_floating_point:
            raise ValueError("Model parameters require a floating-point dtype")
        channels = settings["channels"]
        groups = 8 if channels % 8 == 0 else 1
        options = {"device": device, "dtype": dtype}
        self.stem = nn.Sequential(
            nn.Conv2d(PLANES, channels, 3, padding=1, **options),
            nn.GroupNorm(groups, channels, **options),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*(
            ResidualBlock(channels, groups, **options) for _ in range(settings["blocks"])
        ))
        self.output_dim = channels

    def forward(self, observations: Tensor) -> Tensor:
        return self.blocks(self.stem(board_planes(observations)))
