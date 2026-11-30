# builtin

# external
import torch
from torch import Tensor

# internal
from src.rl.agent.selection.base import ActMode, ActionSelection, SelectionStrategy
from src.rl.agent.selection.masking import masked_scores
from src.rl.models import Prediction


def validate_regularization(alpha: float, beta: float):
    if not 0.0 <= alpha < float("inf") or not 0.0 <= beta < float("inf"):
        raise ValueError("KLENT alpha and beta must be finite and nonnegative")
    if alpha + beta <= 0.0:
        raise ValueError("KLENT requires alpha + beta to be positive")


def improved_log_policy(
    policy_logits: Tensor, action_values: Tensor, legal_mask: Tensor, alpha: float, beta: float
) -> Tensor:
    log_prior = policy_logits.masked_fill(~legal_mask, -torch.inf).log_softmax(dim=-1)
    scores = (action_values + beta * log_prior) / (alpha + beta)
    return scores.masked_fill(~legal_mask, -torch.inf).log_softmax(dim=-1)


class KLENTSampling(SelectionStrategy):
    def __init__(self, alpha: float = 0.03, beta: float = 0.1):
        validate_regularization(alpha, beta)
        self.alpha = float(alpha)
        self.beta = float(beta)

    def select(
        self,
        prediction: Prediction,
        legal_mask: Tensor,
        *,
        mode: ActMode,
        generator: torch.Generator | None = None,
    ) -> ActionSelection:
        if prediction.policy_logits is None or prediction.action_values is None:
            raise ValueError("KLENT selection requires policy logits and action values")
        logits = masked_scores(prediction.policy_logits, legal_mask)
        if mode == "evaluate":
            return ActionSelection(int(logits.argmax().item()), 0.0)
        masked_scores(prediction.action_values, legal_mask)
        log_probabilities = improved_log_policy(
            prediction.policy_logits, prediction.action_values, legal_mask, self.alpha, self.beta
        )[0]
        index = int(torch.multinomial(log_probabilities.exp(), 1, generator=generator).item())
        return ActionSelection(index, float(log_probabilities[index].item()))
