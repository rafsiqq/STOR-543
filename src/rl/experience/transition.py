# builtin
from collections.abc import Hashable
from dataclasses import dataclass

# external
from torch import Tensor

# internal


@dataclass(frozen=True)
class LearningTransition:
    observation: Tensor
    action_index: int
    reward: float
    next_observation: Tensor
    terminated: bool
    truncated: bool
    trajectory_id: Hashable
    decision_index: int
    legal_mask: Tensor
    next_action_index: int | None = None
    decision_steps: int = 1
    next_legal_mask: Tensor | None = None
