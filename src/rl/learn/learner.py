# builtin
from abc import ABC, abstractmethod
from collections.abc import Hashable
from math import isfinite
from typing import Any

# external
import torch
from torch import Tensor, nn
from torch.optim import Optimizer, SGD

# internal
from src.rl.experience import LearningTransition
from src.rl.models import Prediction


class Learner(ABC):
    def __init__(
        self,
        model: nn.Module,
        *,
        discount: float = 0.99,
        learning_rate: float = 0.01,
        optimizer: Optimizer | None = None,
        max_grad_norm: float | None = None,
        bootstrap_on_truncation: bool = True,
    ):
        if not 0.0 <= discount <= 1.0:
            raise ValueError("Discount must lie between 0 and 1")
        if max_grad_norm is not None and (not isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError("Gradient clipping requires a finite positive maximum norm")
        self.model = model
        self.discount = discount
        self.max_grad_norm = max_grad_norm
        self.bootstrap_on_truncation = bootstrap_on_truncation
        self.parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        self.optimizer = optimizer if optimizer is not None else SGD(self.parameters, lr=learning_rate)
        owned = [parameter for group in self.optimizer.param_groups for parameter in group["params"]]
        if len(owned) != len({id(parameter) for parameter in owned}):
            raise ValueError("Optimizer must not contain duplicate parameters")
        if {id(parameter) for parameter in owned} != {id(parameter) for parameter in self.parameters}:
            raise ValueError("Optimizer must own the model's trainable parameters exactly once")
        self._consumed: set[tuple[Hashable, int]] = set()
        self._last_decisions: dict[Hashable, int] = {}

    @abstractmethod
    def update(self, transition: LearningTransition) -> dict[str, float]:
        pass

    def reset(self):
        self._consumed.clear()
        self._last_decisions.clear()

    def finish_episode(self) -> dict[str, float] | None:
        return None

    def _check_transition(self, transition: LearningTransition) -> bool:
        key = (transition.trajectory_id, transition.decision_index)
        if key in self._consumed:
            return False
        if transition.decision_index <= self._last_decisions.get(transition.trajectory_id, -1):
            raise ValueError("Transitions must be updated in order within each trajectory")
        if transition.decision_steps < 1:
            raise ValueError("A transition must span at least one player decision")
        if transition.observation.ndim != 2 or transition.observation.shape[0] != 1:
            raise ValueError("Online learners require observations shaped [1, features]")
        if transition.next_observation.shape != transition.observation.shape:
            raise ValueError("Current and next observations must have matching shapes")
        mask = transition.legal_mask
        if mask.ndim != 1 or mask.dtype != torch.bool:
            raise ValueError("Legal mask must be a one-dimensional boolean tensor")
        if not 0 <= transition.action_index < mask.numel() or not mask[transition.action_index].item():
            raise ValueError("The recorded action must be legal")
        return True

    def _mark_consumed(self, transition: LearningTransition):
        self._consumed.add((transition.trajectory_id, transition.decision_index))
        self._last_decisions[transition.trajectory_id] = transition.decision_index

    def _should_bootstrap(self, transition: LearningTransition) -> bool:
        return not transition.terminated and (
            not transition.truncated or self.bootstrap_on_truncation
        )

    def _bootstrap_prediction(self, observation: Tensor) -> Prediction:
        modes = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            with torch.no_grad():
                return self.model(observation)
        finally:
            for module, training in modes:
                module.training = training

    def _apply_loss(self, loss: Tensor) -> float:
        if not torch.isfinite(loss).item():
            raise ValueError("Learner loss must be finite")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        return self._step_optimizer()

    def _step_optimizer(self) -> float:
        gradient_norm = nn.utils.clip_grad_norm_(
            self.parameters,
            self.max_grad_norm if self.max_grad_norm is not None else float("inf"),
            error_if_nonfinite=True,
        )
        self.optimizer.step()
        return float(gradient_norm.item())

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "discount": self.discount,
            "max_grad_norm": self.max_grad_norm,
            "bootstrap_on_truncation": self.bootstrap_on_truncation,
            "consumed": list(self._consumed),
            "last_decisions": dict(self._last_decisions),
        }

    def load_state_dict(self, state: dict[str, Any]):
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.discount = state["discount"]
        self.max_grad_norm = state["max_grad_norm"]
        self.bootstrap_on_truncation = state["bootstrap_on_truncation"]
        self._consumed = set(state["consumed"])
        self._last_decisions = dict(state["last_decisions"])
