# builtin
from collections.abc import Sequence
from math import isfinite
from typing import Any

# external
import torch
from torch import Tensor, nn
from torch.optim import Adam, Optimizer

# internal
from src.rl.experience import LearningTransition
from src.rl.learn.advantage import generalized_advantages
from src.rl.models import Prediction


class ProximalPolicyOptimization:
    def __init__(
        self,
        model: nn.Module,
        *,
        discount: float = 0.99,
        trace_lambda: float = 0.95,
        learning_rate: float = 3e-4,
        optimizer: Optimizer | None = None,
        clip_ratio: float = 0.2,
        epochs: int = 4,
        batch_size: int = 64,
        value_loss_weight: float = 0.5,
        entropy_weight: float = 0.01,
        max_grad_norm: float | None = 0.5,
        normalize_advantages: bool = True,
        bootstrap_on_truncation: bool = True,
        generator: torch.Generator | None = None,
    ):
        if not 0.0 < clip_ratio < 1.0:
            raise ValueError("Clip ratio must lie strictly between 0 and 1")
        if epochs < 1 or batch_size < 1:
            raise ValueError("Epochs and batch size must be positive")
        if value_loss_weight < 0 or entropy_weight < 0:
            raise ValueError("Loss weights must be non-negative")
        if max_grad_norm is not None and (not isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError("Gradient clipping requires a finite positive maximum norm")
        self.model = model
        self.discount = discount
        self.trace_lambda = trace_lambda
        self.clip_ratio = clip_ratio
        self.epochs = epochs
        self.batch_size = batch_size
        self.value_loss_weight = value_loss_weight
        self.entropy_weight = entropy_weight
        self.max_grad_norm = max_grad_norm
        self.normalize_advantages = normalize_advantages
        self.bootstrap_on_truncation = bootstrap_on_truncation
        self.generator = generator
        self.parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        self.optimizer = optimizer if optimizer is not None else Adam(self.parameters, lr=learning_rate)

    def fit(self, transitions: Sequence[LearningTransition]) -> dict[str, float]:
        if not transitions:
            raise ValueError("A rollout requires at least one transition")
        observations = torch.cat([transition.observation for transition in transitions])
        next_observations = torch.cat([transition.next_observation for transition in transitions])
        masks = torch.stack([transition.legal_mask for transition in transitions])
        actions = torch.tensor(
            [transition.action_index for transition in transitions], device=observations.device
        )
        if not masks.gather(1, actions.unsqueeze(1)).all().item():
            raise ValueError("Every recorded action must be legal")

        old_log_probabilities, old_values, next_values = self._behavior(
            observations, next_observations, masks, actions
        )
        estimate = generalized_advantages(
            transitions,
            old_values,
            next_values,
            discount=self.discount,
            trace_lambda=self.trace_lambda,
            bootstrap_on_truncation=self.bootstrap_on_truncation,
        )
        advantages = estimate.advantages
        if self.normalize_advantages and len(transitions) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        self.model.train()
        metrics: dict[str, float] = {}
        for _ in range(self.epochs):
            order = torch.randperm(len(transitions), generator=self.generator, device=observations.device)
            for batch in order.split(self.batch_size):
                metrics = self._step(
                    observations[batch],
                    masks[batch],
                    actions[batch],
                    old_log_probabilities[batch],
                    advantages[batch],
                    estimate.returns[batch],
                )
        return metrics

    def policy_loss(self, log_probabilities: Tensor, old_log_probabilities: Tensor, advantages: Tensor) -> Tensor:
        ratio = (log_probabilities - old_log_probabilities).exp()
        clipped = ratio.clamp(1.0 - self.clip_ratio, 1.0 + self.clip_ratio)
        return -torch.min(ratio * advantages, clipped * advantages).mean()

    def _behavior(
        self, observations: Tensor, next_observations: Tensor, masks: Tensor, actions: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        modes = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            with torch.no_grad():
                log_probabilities, _, values = self._evaluate(observations, masks, actions)
                next_values = self._heads(self.model(next_observations))[1]
        finally:
            for module, training in modes:
                module.training = training
        return log_probabilities.detach(), values.detach(), next_values.detach()

    def _evaluate(self, observations: Tensor, masks: Tensor, actions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits, values = self._heads(self.model(observations))
        log_distribution = logits.masked_fill(~masks, -torch.inf).log_softmax(dim=-1)
        entropy = -(log_distribution.exp() * log_distribution.masked_fill(~masks, 0.0)).sum(dim=-1)
        return log_distribution.gather(1, actions.unsqueeze(1)).squeeze(1), entropy, values

    def _heads(self, prediction: Prediction) -> tuple[Tensor, Tensor]:
        if prediction.policy_logits is None or prediction.values is None:
            raise ValueError("PPO requires policy logits and state values")
        return prediction.policy_logits, prediction.values

    def _step(
        self,
        observations: Tensor,
        masks: Tensor,
        actions: Tensor,
        old_log_probabilities: Tensor,
        advantages: Tensor,
        returns: Tensor,
    ) -> dict[str, float]:
        log_probabilities, entropy, values = self._evaluate(observations, masks, actions)
        policy_loss = self.policy_loss(log_probabilities, old_log_probabilities, advantages)
        value_loss = 0.5 * (returns - values).square().mean()
        loss = policy_loss + self.value_loss_weight * value_loss - self.entropy_weight * entropy.mean()
        if not torch.isfinite(loss).item():
            raise ValueError("Learner loss must be finite")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(
            self.parameters,
            self.max_grad_norm if self.max_grad_norm is not None else float("inf"),
            error_if_nonfinite=True,
        )
        self.optimizer.step()
        ratio = (log_probabilities.detach() - old_log_probabilities).exp()
        return {
            "loss": float(loss.detach().item()),
            "policy_loss": float(policy_loss.detach().item()),
            "value_loss": float(value_loss.detach().item()),
            "entropy": float(entropy.detach().mean().item()),
            "clip_fraction": float(((ratio - 1.0).abs() > self.clip_ratio).float().mean().item()),
            "gradient_norm": float(gradient_norm.item()),
        }

    def state_dict(self) -> dict[str, Any]:
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state: dict[str, Any]):
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
