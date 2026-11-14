# builtin
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

# external
import torch
from torch import Tensor

# internal
from src.rl.models import Prediction


ActMode = Literal["collect", "evaluate"]


@dataclass(frozen=True)
class ActionSelection:
    index: int
    log_probability: float


class SelectionStrategy(ABC):
    @abstractmethod
    def select(
        self,
        prediction: Prediction,
        legal_mask: Tensor,
        *,
        mode: ActMode,
        generator: torch.Generator | None = None,
    ) -> ActionSelection:
        pass

