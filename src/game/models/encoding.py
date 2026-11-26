# builtin
from collections.abc import Sequence
from numbers import Integral

# external
import numpy as np
import torch
from torch import Tensor

# internal
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM
from src.game.elements import GameState


class GameObservationEncoder:
    def encode(
        self,
        state: GameState,
        *,
        player_index: int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        return self.encode_batch(
            [state],
            player_indices=None if player_index is None else [player_index],
            device=device,
            dtype=dtype,
        )

    def encode_batch(
        self,
        states: Sequence[GameState],
        *,
        player_indices: Sequence[int] | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        if not dtype.is_floating_point:
            raise ValueError("Observations require a floating-point dtype")
        if player_indices is not None and len(player_indices) != len(states):
            raise ValueError("Each state requires one player perspective")

        observations = []
        for index, state in enumerate(states):
            if state.board.shape != (BOARD_SIZE, BOARD_SIZE):
                raise ValueError("Observation board has the wrong shape")
            player = state.get_player_index() if player_indices is None else player_indices[index]
            if isinstance(player, bool) or not isinstance(player, Integral) or player not in (1, 2):
                raise ValueError("Player perspective must be 1 or 2")
            board = state.board.reshape(-1)
            next_player = 1 if (np.count_nonzero(board) // 2) % 2 else 2
            next_turn = np.array([
                not state.is_terminal() and next_player == player,
                not state.is_terminal() and next_player == 3 - player,
            ])
            observations.append(np.concatenate((board == player, board == 3 - player, next_turn)))

        if not observations:
            return torch.empty((0, MODEL_IN_DIM), device=device, dtype=dtype)
        return torch.tensor(np.stack(observations), device=device, dtype=dtype)
