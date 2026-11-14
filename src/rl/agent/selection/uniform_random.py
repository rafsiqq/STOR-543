# builtin
from math import log

# external
import torch
from torch import Tensor

# internal
from src.rl.agent.selection.base import ActMode, ActionSelection, SelectionStrategy
from src.rl.models import Prediction


class UniformRandom(SelectionStrategy):
    def select(
        self,
        prediction: Prediction,
        legal_mask: Tensor,
        *,
        mode: ActMode,
        generator: torch.Generator | None = None,
    ) -> ActionSelection:
        if legal_mask.ndim != 1 or legal_mask.dtype != torch.bool:
            raise ValueError("Legal mask must be a one-dimensional boolean tensor")
        indices = legal_mask.nonzero().flatten()
        if indices.numel() == 0:
            raise ValueError("No legal actions available for selection")
        offset = torch.randint(indices.numel(), (1,), device=indices.device, generator=generator)
        return ActionSelection(int(indices[offset].item()), -log(indices.numel()))
