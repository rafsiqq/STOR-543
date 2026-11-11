# builtin

# external
import torch
from torch import Tensor

# internal
from src.rl.agent.selection.base import ActMode, ActionSelection, SelectionStrategy
from src.rl.agent.selection.masking import masked_scores
from src.rl.models import Prediction


class EpsilonGreedy(SelectionStrategy):
    def __init__(self, epsilon: float = 0.05):
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("Epsilon must lie between 0 and 1")
        self.epsilon = epsilon

    def select(
        self,
        prediction: Prediction,
        legal_mask: Tensor,
        *,
        mode: ActMode,
        generator: torch.Generator | None = None,
    ) -> ActionSelection:
        if prediction.action_values is None:
            raise ValueError("Epsilon-greedy selection requires action values")
        scores = masked_scores(prediction.action_values, legal_mask)
        best = int(scores.argmax().item())
        if mode == "evaluate":
            return ActionSelection(best, 0.0)
        probabilities = legal_mask.to(dtype=scores.dtype)
        probabilities *= self.epsilon / probabilities.sum()
        probabilities[best] += 1.0 - self.epsilon
        index = int(torch.multinomial(probabilities, 1, generator=generator).item())
        return ActionSelection(index, float(probabilities[index].log().item()))
