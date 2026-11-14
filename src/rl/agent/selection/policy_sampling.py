# builtin

# external
import torch
from torch import Tensor

# internal
from src.rl.agent.selection.base import ActMode, ActionSelection, SelectionStrategy
from src.rl.agent.selection.masking import masked_scores
from src.rl.models import Prediction


class PolicySampling(SelectionStrategy):
    def select(
        self,
        prediction: Prediction,
        legal_mask: Tensor,
        *,
        mode: ActMode,
        generator: torch.Generator | None = None,
    ) -> ActionSelection:
        if prediction.policy_logits is None:
            raise ValueError("Policy sampling requires policy logits")
        logits = masked_scores(prediction.policy_logits, legal_mask)
        if mode == "evaluate":
            return ActionSelection(int(logits.argmax().item()), 0.0)
        log_probabilities = logits.log_softmax(dim=-1)
        index = int(torch.multinomial(log_probabilities.exp(), 1, generator=generator).item())
        return ActionSelection(index, float(log_probabilities[index].item()))

