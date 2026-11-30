# builtin

# external
import torch
from torch import Tensor, nn

# internal
from src.game.constants import BOARD_SIZE
from src.game.models.resnet import GameResidualModel


class GameResTNetModel(GameResidualModel):
    def __init__(
        self,
        *,
        policy: bool = False,
        value: bool = False,
        action_value: bool = False,
        channels: int = 32,
        blocks: int = 2,
        layers: int = 1,
        attention_heads: int = 4,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__(
            policy=policy, value=value, action_value=action_value,
            channels=channels, blocks=blocks, device=device, dtype=dtype,
        )
        if any(type(count) is not int or count < 1 for count in (layers, attention_heads)):
            raise ValueError("layers and attention_heads must be positive integers")
        if channels % attention_heads:
            raise ValueError("channels must be divisible by attention_heads")
        options = {"device": device, "dtype": dtype}
        self.positions = nn.Parameter(torch.empty(1, BOARD_SIZE * BOARD_SIZE, channels, **options))
        nn.init.trunc_normal_(self.positions, std=0.02)
        layer = nn.TransformerEncoderLayer(
            channels, attention_heads, dim_feedforward=2 * channels, dropout=0.0,
            batch_first=True, norm_first=True, **options,
        )
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def features(self, observations: Tensor) -> Tensor:
        local = super().features(observations)
        tokens = local.flatten(2).transpose(1, 2)
        tokens = tokens + self.transformer(tokens + self.positions)
        return tokens.transpose(1, 2).reshape(local.shape)
