# builtin
from collections.abc import Hashable
from math import exp, isfinite
from typing import Any

# external
import torch
from torch import Tensor, nn
from torch.optim import Adam, Optimizer

# internal
from src.rl.agent.selection.klent import improved_log_policy, validate_regularization
from src.rl.experience import LearningTransition
from src.rl.learn.learner import Learner
from src.rl.models import Prediction


BUFFER_FIELDS = ("observations", "legal_masks", "policy_targets", "action_indices", "returns")
FIT_METRICS = ("loss", "policy_loss", "value_loss", "q_value", "gradient_norm")


class KLENT(Learner):
    def __init__(
        self,
        model: nn.Module,
        *,
        alpha: float = 0.03,
        beta: float = 0.1,
        return_lambda: float = exp(-1 / 8),
        discount: float = 1.0,
        learning_rate: float = 1e-3,
        buffer_size: int = 2048,
        batch_size: int = 128,
        epochs: int = 1,
        value_loss_weight: float = 1.0,
        max_grad_norm: float | None = None,
        bootstrap_on_truncation: bool = True,
        seed: int | None = None,
        optimizer: Optimizer | None = None,
    ):
        validate_regularization(alpha, beta)
        if not 0.0 <= return_lambda <= 1.0:
            raise ValueError("return_lambda must lie between 0 and 1")
        if any(type(value) is not int or value < 1 for value in (buffer_size, batch_size, epochs)):
            raise ValueError("KLENT buffer_size, batch_size, and epochs must be positive integers")
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if not isfinite(value_loss_weight) or value_loss_weight <= 0:
            raise ValueError("Value loss weight must be finite and positive")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer or null")

        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        super().__init__(
            model,
            discount=discount,
            learning_rate=learning_rate,
            optimizer=optimizer if optimizer is not None else Adam(parameters, lr=learning_rate),
            max_grad_norm=max_grad_norm,
            bootstrap_on_truncation=bootstrap_on_truncation,
        )
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.return_lambda = float(return_lambda)
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.epochs = epochs
        self.value_loss_weight = float(value_loss_weight)
        self.sampler = torch.Generator(device="cpu")
        if seed is None:
            self.sampler.seed()
        else:
            self.sampler.manual_seed(seed)
        self._open: dict[Hashable, list[LearningTransition]] = {}
        self._buffer: dict[str, list[Tensor]] = {name: [] for name in BUFFER_FIELDS}
        self._buffered = 0
        self._gradient_steps = 0
        self._fits = 0

    def reset(self):
        super().reset()
        self._open.clear()

    def update(self, transition: LearningTransition) -> dict[str, float]:
        if not self._check_transition(transition):
            return {"updated": 0.0}
        self._check_next_mask(transition)
        self._mark_consumed(transition)
        self._open.setdefault(transition.trajectory_id, []).append(transition)
        if not (transition.terminated or transition.truncated):
            return {"updated": 0.0, "buffer_size": float(self._buffered)}
        self._store_trajectory(self._open.pop(transition.trajectory_id))
        if self._open or self._buffered < self.buffer_size:
            return {"updated": 0.0, "buffer_size": float(self._buffered)}
        return self._fit()

    def _check_next_mask(self, transition: LearningTransition):
        if not self._should_bootstrap(transition):
            return
        mask = transition.next_legal_mask
        if (
            not isinstance(mask, Tensor)
            or mask.ndim != 1
            or mask.dtype != torch.bool
            or mask.shape != transition.legal_mask.shape
            or not mask.any().item()
        ):
            raise ValueError("Bootstrapping transitions require a nonempty next legal mask")

    def _check_prediction(self, prediction: Prediction, legal_masks: Tensor):
        if prediction.policy_logits is None or prediction.action_values is None:
            raise ValueError("KLENT requires policy logits and action values")
        if not legal_masks.any(dim=-1).all().item():
            raise ValueError("Each KLENT legal mask must allow at least one action")
        for scores in (prediction.policy_logits, prediction.action_values):
            if scores.shape != legal_masks.shape:
                raise ValueError("KLENT predictions must be shaped [batch, actions] like the legal masks")
            if not torch.isfinite(scores[legal_masks]).all().item():
                raise ValueError("KLENT predictions must be finite on legal actions")

    def _improved_policy(self, prediction: Prediction, legal_masks: Tensor) -> Tensor:
        self._check_prediction(prediction, legal_masks)
        return improved_log_policy(
            prediction.policy_logits, prediction.action_values, legal_masks, self.alpha, self.beta
        ).exp()

    @torch.no_grad()
    def _store_trajectory(self, transitions: list[LearningTransition]):
        parameter = next(self.model.parameters())
        options = {"device": parameter.device, "dtype": parameter.dtype}
        observations = torch.cat([transition.observation for transition in transitions]).to(**options)
        legal_masks = torch.stack([transition.legal_mask for transition in transitions]).to(parameter.device)
        policy_targets = self._improved_policy(self._bootstrap_prediction(observations), legal_masks)

        bootstrapped = [self._should_bootstrap(transition) for transition in transitions]
        next_values = torch.zeros(len(transitions), **options)
        if any(bootstrapped):
            rows = [transition for transition, keep in zip(transitions, bootstrapped) if keep]
            next_observations = torch.cat([transition.next_observation for transition in rows]).to(**options)
            next_masks = torch.stack([transition.next_legal_mask for transition in rows]).to(parameter.device)
            next_prediction = self._bootstrap_prediction(next_observations)
            probabilities = self._improved_policy(next_prediction, next_masks)
            next_q = next_prediction.action_values.masked_fill(~next_masks, 0.0)
            next_values[torch.tensor(bootstrapped, device=parameter.device)] = (probabilities * next_q).sum(dim=-1)

        returns = torch.empty_like(next_values)
        following = next_values[-1]
        for index in reversed(range(len(transitions))):
            transition = transitions[index]
            if index < len(transitions) - 1:
                following = (1.0 - self.return_lambda) * next_values[index] + self.return_lambda * following
            following = transition.reward + self.discount ** transition.decision_steps * following
            returns[index] = following
        if not torch.isfinite(returns).all().item() or not torch.isfinite(policy_targets).all().item():
            raise ValueError("KLENT targets must be finite")

        samples = {
            "observations": observations,
            "legal_masks": legal_masks,
            "policy_targets": policy_targets,
            "action_indices": torch.tensor(
                [transition.action_index for transition in transitions], device=parameter.device
            ),
            "returns": returns,
        }
        for name, value in samples.items():
            self._buffer[name].append(value)
        self._buffered += len(transitions)

    def _fit(self) -> dict[str, float]:
        data = {name: torch.cat(parts) for name, parts in self._buffer.items()}
        totals = dict.fromkeys(FIT_METRICS, 0.0)
        steps = 0
        self.model.train()
        for _ in range(self.epochs):
            order = torch.randperm(self._buffered, generator=self.sampler).to(data["returns"].device)
            for start in range(0, self._buffered, self.batch_size):
                rows = order[start:start + self.batch_size]
                metrics = self._fit_batch({name: value[rows] for name, value in data.items()})
                for name in FIT_METRICS:
                    totals[name] += metrics[name]
                steps += 1
        entropy = -torch.special.xlogy(data["policy_targets"], data["policy_targets"]).sum(dim=-1).mean()
        samples = self._buffered
        self._buffer = {name: [] for name in BUFFER_FIELDS}
        self._buffered = 0
        self._gradient_steps += steps
        self._fits += 1
        return {
            "updated": 1.0,
            **{name: value / steps for name, value in totals.items()},
            "target": float(data["returns"].mean().item()),
            "improved_policy_entropy": float(entropy.item()),
            "samples": float(samples),
            "gradient_steps": float(steps),
            "buffer_size": 0.0,
        }

    def _fit_batch(self, batch: dict[str, Tensor]) -> dict[str, float]:
        legal_masks = batch["legal_masks"]
        prediction: Prediction = self.model(batch["observations"])
        self._check_prediction(prediction, legal_masks)
        log_probabilities = prediction.policy_logits.masked_fill(~legal_masks, -torch.inf).log_softmax(dim=-1)
        log_probabilities = log_probabilities.masked_fill(~legal_masks, 0.0)
        policy_loss = -(batch["policy_targets"] * log_probabilities).sum(dim=-1).mean()
        q_values = prediction.action_values.gather(1, batch["action_indices"].unsqueeze(1)).squeeze(1)
        value_loss = (q_values - batch["returns"]).square().mean()
        loss = policy_loss + self.value_loss_weight * value_loss
        gradient_norm = self._apply_loss(loss)
        return {
            "loss": float(loss.detach().item()),
            "policy_loss": float(policy_loss.detach().item()),
            "value_loss": float(value_loss.detach().item()),
            "q_value": float(q_values.detach().mean().item()),
            "gradient_norm": gradient_norm,
        }

    def state_dict(self) -> dict[str, Any]:
        if self._open:
            raise RuntimeError("KLENT state can only be saved between completed trajectories")
        state = super().state_dict()
        state.update({
            "alpha": self.alpha,
            "beta": self.beta,
            "return_lambda": self.return_lambda,
            "buffer_size": self.buffer_size,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "value_loss_weight": self.value_loss_weight,
            "sampler_state": self.sampler.get_state(),
            "buffer": {name: torch.cat(parts) for name, parts in self._buffer.items()} if self._buffered else None,
            "buffered": self._buffered,
            "gradient_steps": self._gradient_steps,
            "fits": self._fits,
        })
        return state

    def load_state_dict(self, state: dict[str, Any]):
        if state.get("alpha") != self.alpha or state.get("beta") != self.beta:
            raise ValueError("Checkpoint KLENT alpha and beta must match the configured selection strategy")
        sizes = {name: state.get(name) for name in ("buffer_size", "batch_size", "epochs")}
        if any(type(value) is not int or value < 1 for value in sizes.values()):
            raise ValueError("Invalid KLENT checkpoint hyperparameters")
        return_lambda = state.get("return_lambda")
        value_loss_weight = state.get("value_loss_weight")
        if not isinstance(return_lambda, float) or not 0.0 <= return_lambda <= 1.0:
            raise ValueError("Invalid KLENT checkpoint return_lambda")
        if not isinstance(value_loss_weight, float) or not isfinite(value_loss_weight) or value_loss_weight <= 0:
            raise ValueError("Invalid KLENT checkpoint value_loss_weight")
        counters = {name: state.get(name) for name in ("buffered", "gradient_steps", "fits")}
        if any(type(value) is not int or value < 0 for value in counters.values()):
            raise ValueError("Invalid KLENT checkpoint counters")
        buffer = state.get("buffer")
        if (buffer is None) != (counters["buffered"] == 0):
            raise ValueError("KLENT checkpoint buffer does not match its sample count")
        if buffer is not None and (
            not isinstance(buffer, dict)
            or set(buffer) != set(BUFFER_FIELDS)
            or any(
                not isinstance(value, Tensor) or value.shape[0] != counters["buffered"]
                for value in buffer.values()
            )
        ):
            raise ValueError("Invalid KLENT checkpoint buffer")

        super().load_state_dict(state)
        parameter = next(self.model.parameters())
        self.sampler.set_state(state["sampler_state"])
        self.return_lambda = return_lambda
        self.value_loss_weight = value_loss_weight
        self.buffer_size = sizes["buffer_size"]
        self.batch_size = sizes["batch_size"]
        self.epochs = sizes["epochs"]
        self._buffer = {
            name: [] if buffer is None else [buffer[name].to(parameter.device)]
            for name in BUFFER_FIELDS
        }
        self._buffered = counters["buffered"]
        self._gradient_steps = counters["gradient_steps"]
        self._fits = counters["fits"]
        self._open.clear()
