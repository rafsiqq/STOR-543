# builtin
from collections.abc import Sequence
from math import isclose, isfinite

# external
import numpy as np
import torch

# internal
from src.game.collect import GameSearchSample
from src.game.constants import POLICY_OUT_DIM
from src.game.models import GameObservationEncoder
from src.rl.experience import SearchBatch


class GameSearchSampleEncoder:
    def __init__(self, encoder: GameObservationEncoder | None = None):
        self.encoder = encoder if encoder is not None else GameObservationEncoder()

    def encode(
        self,
        sample: GameSearchSample,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> SearchBatch:
        return self.encode_batch([sample], device=device, dtype=dtype)

    def encode_batch(
        self,
        samples: Sequence[GameSearchSample],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> SearchBatch:
        observations = self.encoder.encode_batch(
            [sample.state for sample in samples],
            player_indices=[sample.player_index for sample in samples],
            device=device,
            dtype=dtype,
        )
        legal_masks = np.zeros((len(samples), POLICY_OUT_DIM), dtype=np.bool_)
        policy_targets = np.zeros((len(samples), POLICY_OUT_DIM), dtype=np.float64)
        outcomes = []
        for row, sample in enumerate(samples):
            state = sample.state
            if state.is_terminal() or sample.player_index != state.get_player_index():
                raise ValueError("Search samples require a nonterminal state and its acting player")
            if not isfinite(sample.outcome) or not -1 <= sample.outcome <= 1:
                raise ValueError("Search outcomes must be finite and between -1 and 1")
            legal_actions = set(state.get_valid_actions())
            target = sample.policy_target
            if not target or any(action not in legal_actions for action in target):
                raise ValueError("Search policy targets must contain only legal actions")
            if any(not isfinite(value) or value < 0 for value in target.values()):
                raise ValueError("Search policy targets must be finite and nonnegative")
            if not isclose(sum(target.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("Search policy targets must sum to one")
            legal_masks[row] = state.get_legal_action_mask()
            for action, probability in target.items():
                policy_targets[row, action.flattened_index()] = probability
            outcomes.append(sample.outcome)

        return SearchBatch(
            observations=observations,
            legal_masks=torch.tensor(legal_masks, device=device, dtype=torch.bool),
            policy_targets=torch.tensor(policy_targets, device=device, dtype=dtype),
            outcomes=torch.tensor(outcomes, device=device, dtype=dtype),
        )
