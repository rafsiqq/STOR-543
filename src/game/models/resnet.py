# builtin

# external
import torch
from torch import Tensor, nn

# internal
from src.game.constants import BOARD_SIZE
from src.game.models.planes import PLANES, board_planes
from src.rl.models import Prediction


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, groups: int, **options):
        super().__init__()
        self.first = nn.Conv2d(channels, channels, kernel_size=3, padding=1, **options)
        self.first_norm = nn.GroupNorm(groups, channels, **options)
        self.second = nn.Conv2d(channels, channels, kernel_size=3, padding=1, **options)
        self.second_norm = nn.GroupNorm(groups, channels, **options)

    def forward(self, features: Tensor) -> Tensor:
        hidden = self.first_norm(self.first(features)).relu()
        return (features + self.second_norm(self.second(hidden))).relu()


class GameResidualModel(nn.Module):
    def __init__(
        self,
        *,
        policy: bool = False,
        value: bool = False,
        action_value: bool = False,
        channels: int = 32,
        blocks: int = 2,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if not any((policy, value, action_value)):
            raise ValueError("A model requires at least one prediction head")
        if not dtype.is_floating_point:
            raise ValueError("Model parameters require a floating-point dtype")
        if any(type(count) is not int or count < 1 for count in (channels, blocks)):
            raise ValueError("channels and blocks must be positive integers")
        options = {"device": device, "dtype": dtype}
        groups = 8 if channels % 8 == 0 else 1
        self.stem = nn.Sequential(
            nn.Conv2d(PLANES, channels, kernel_size=3, padding=1, **options),
            nn.GroupNorm(groups, channels, **options),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*(ResidualBlock(channels, groups, **options) for _ in range(blocks)))
        self.policy_head = nn.Conv2d(channels, 1, kernel_size=1, **options) if policy else None
        self.q_head = nn.Conv2d(channels, 1, kernel_size=1, **options) if action_value else None
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, **options),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(BOARD_SIZE * BOARD_SIZE, 64, **options),
            nn.ReLU(),
            nn.Linear(64, 1, **options),
            nn.Tanh(),
        ) if value else None

    def features(self, observations: Tensor) -> Tensor:
        return self.blocks(self.stem(board_planes(observations)))

    def forward(self, observations: Tensor) -> Prediction:
        features = self.features(observations)
        return Prediction(
            policy_logits=self.policy_head(features).flatten(1) if self.policy_head is not None else None,
            values=self.value_head(features).squeeze(-1) if self.value_head is not None else None,
            action_values=self.q_head(features).flatten(1) if self.q_head is not None else None,
        )
