# builtin
from dataclasses import dataclass

# external
from torch import Tensor

# internal


@dataclass(frozen=True)
class SearchBatch:
    observations: Tensor
    legal_masks: Tensor
    policy_targets: Tensor
    outcomes: Tensor
