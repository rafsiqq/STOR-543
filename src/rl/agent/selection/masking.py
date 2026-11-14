# builtin

# external
import torch
from torch import Tensor

# internal


def masked_scores(scores: Tensor, legal_mask: Tensor) -> Tensor:
    if scores.ndim != 2 or scores.shape[0] != 1:
        raise ValueError("Action selection requires predictions shaped [1, actions]")
    if legal_mask.dtype != torch.bool or legal_mask.shape != scores.shape[1:]:
        raise ValueError("Legal mask must be boolean and match the action dimension")
    if not legal_mask.any().item():
        raise ValueError("No legal actions available for selection")
    if not torch.isfinite(scores[0, legal_mask]).all().item():
        raise ValueError("Legal action predictions must be finite")
    return scores[0].masked_fill(~legal_mask, -torch.inf)

