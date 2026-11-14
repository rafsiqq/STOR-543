# builtin
from dataclasses import dataclass

# external
from torch import Tensor

# internal


@dataclass(frozen=True)
class Prediction:
    policy_logits: Tensor | None = None
    values: Tensor | None = None
    action_values: Tensor | None = None
