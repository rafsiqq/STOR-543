# builtin
from collections.abc import Sequence
from dataclasses import dataclass

# external
import torch
from torch import Tensor

# internal
from src.rl.experience import LearningTransition


@dataclass(frozen=True)
class AdvantageEstimate:
    advantages: Tensor
    returns: Tensor


def generalized_advantages(
    transitions: Sequence[LearningTransition],
    values: Tensor,
    next_values: Tensor,
    *,
    discount: float,
    trace_lambda: float,
    bootstrap_on_truncation: bool = True,
) -> AdvantageEstimate:
    if values.shape != (len(transitions),) or next_values.shape != values.shape:
        raise ValueError("Advantages require one value and one next value per transition")
    if not 0.0 <= discount <= 1.0 or not 0.0 <= trace_lambda <= 1.0:
        raise ValueError("Discount and trace lambda must lie between 0 and 1")

    advantages = torch.zeros_like(values)
    carried: dict = {}
    order = sorted(range(len(transitions)), key=lambda index: transitions[index].decision_index)
    for index in reversed(order):
        transition = transitions[index]
        step_discount = discount ** transition.decision_steps
        ended = transition.terminated or transition.truncated
        bootstraps = not transition.terminated and (not transition.truncated or bootstrap_on_truncation)
        delta = transition.reward - values[index]
        if bootstraps:
            delta = delta + step_discount * next_values[index]
        later = 0.0 if ended else carried.get(transition.trajectory_id, 0.0)
        advantages[index] = delta + step_discount * trace_lambda * later
        carried[transition.trajectory_id] = advantages[index]
    return AdvantageEstimate(advantages, advantages + values)
