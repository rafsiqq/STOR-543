# builtin

# external
import torch
from torch import Tensor, nn

# internal
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM
from src.rl.models import Prediction


class GameConvPolicyQModel(nn.Module):
    def __init__(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if not dtype.is_floating_point:
            raise ValueError("Model parameters require a floating-point dtype")
        channels = [4, 32, 32, 32, 32]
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
        self.policy_output = nn.Conv2d(32, 1, kernel_size=1, device=device, dtype=dtype)
        self.q_output = nn.Conv2d(32, 1, kernel_size=1, device=device, dtype=dtype)

    def forward(self, observations: Tensor) -> Prediction:
        if observations.ndim != 2 or observations.shape[1] != MODEL_IN_DIM:
            raise ValueError(f"Expected observations shaped [batch, {MODEL_IN_DIM}]")
        batch_size = observations.shape[0]
        board_features = observations[:, :2 * BOARD_SIZE * BOARD_SIZE].reshape(
            batch_size, 2, BOARD_SIZE, BOARD_SIZE
        )
        turn_flags = observations[:, 2 * BOARD_SIZE * BOARD_SIZE:].reshape(
            batch_size, 2, 1, 1
        ).expand(-1, -1, BOARD_SIZE, BOARD_SIZE)
        features = self.trunk(torch.cat((board_features, turn_flags), dim=1))
        return Prediction(
            policy_logits=self.policy_output(features).reshape(batch_size, -1),
            action_values=self.q_output(features).reshape(batch_size, -1),
        )
