# builtin

# external
import torch
from torch import Tensor

# internal
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM


PLANES = 4


def board_planes(observations: Tensor) -> Tensor:
    if observations.ndim != 2 or observations.shape[1] != MODEL_IN_DIM:
        raise ValueError(f"Expected observations shaped [batch, {MODEL_IN_DIM}]")
    batch_size = observations.shape[0]
    cells = BOARD_SIZE * BOARD_SIZE
    stones = observations[:, :2 * cells].reshape(batch_size, 2, BOARD_SIZE, BOARD_SIZE)
    turn_flags = observations[:, 2 * cells:].reshape(batch_size, 2, 1, 1).expand(-1, -1, BOARD_SIZE, BOARD_SIZE)
    return torch.cat((stones, turn_flags), dim=1)
