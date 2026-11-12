# builtin
from abc import abstractmethod
from collections.abc import Hashable
from typing import Any

# external
import torch
from torch import Tensor, nn
from torch.optim import Optimizer, SGD

# internal
from src.rl.experience import LearningTransition
from src.rl.learn.learner import Learner
from src.rl.models import Prediction


class TraceLearner(Learner):
    value_metric = "value"

    def __init__(
        self,
        model: nn.Module,
        *,
        trace_lambda: float = 0.9,
        discount: float = 0.99,
        learning_rate: float = 0.01,
        optimizer: Optimizer | None = None,
        max_grad_norm: float | None = None,
        bootstrap_on_truncation: bool = True,
    ):
        super().__init__(
            model,
            discount=discount,
            learning_rate=learning_rate,
            optimizer=optimizer,
            max_grad_norm=max_grad_norm,
            bootstrap_on_truncation=bootstrap_on_truncation,
        )
        if not 0 <= trace_lambda <= 1:
            raise ValueError("trace_lambda must lie between 0 and 1")
        if not isinstance(self.optimizer, SGD) or any(
            group.get(option, 0) for group in self.optimizer.param_groups
            for option in ("momentum", "dampening", "weight_decay", "nesterov", "maximize")
        ):
            raise ValueError("Trace learners require plain SGD without momentum or weight decay")
        self.trace_lambda = trace_lambda
        self._traces: dict[Hashable, list[Tensor]] = {}
        self._trace_decays: dict[Hashable, float] = {}

    def reset(self):
        super().reset()
        self._traces.clear()
        self._trace_decays.clear()

    def end_trajectory(self, trajectory_id: Hashable):
        self._traces.pop(trajectory_id, None)
        self._trace_decays.pop(trajectory_id, None)

    @abstractmethod
    def _current_value(self, prediction: Prediction, transition: LearningTransition) -> Tensor:
        pass

    @abstractmethod
    def _next_value(self, prediction: Prediction, transition: LearningTransition) -> Tensor:
        pass

    def _ready(self, transition: LearningTransition) -> bool:
        return True

    def update(self, transition: LearningTransition) -> dict[str, float]:
        if not self._check_transition(transition):
            return {"updated": 0.0}
        if not self._ready(transition):
            return {"updated": 0.0, "waiting_for_next_action": 1.0}
        self.model.train()
        value = self._current_value(self.model(transition.observation), transition)
        target = value.new_tensor(transition.reward)
        if self._should_bootstrap(transition):
            prediction = self._bootstrap_prediction(transition.next_observation)
            next_value = self._next_value(prediction, transition).detach()
            target = target + self.discount ** transition.decision_steps * next_value
        delta = target - value.detach()
        if not torch.isfinite(delta).item():
            raise ValueError("TD error must be finite")
        gradients = torch.autograd.grad(value, self.parameters, allow_unused=True)
        previous = self._traces.get(transition.trajectory_id)
        decay = self._trace_decays.get(transition.trajectory_id, 0.0)
        traces = []
        for index, (parameter, gradient) in enumerate(zip(self.parameters, gradients)):
            trace = torch.zeros_like(parameter) if previous is None else decay * previous[index]
            if gradient is not None:
                trace = trace + gradient.detach()
            traces.append(trace)
        self.optimizer.zero_grad(set_to_none=True)
        for parameter, trace in zip(self.parameters, traces):
            parameter.grad = -delta * trace
        gradient_norm = self._step_optimizer()
        self._mark_consumed(transition)
        if transition.terminated or transition.truncated:
            self.end_trajectory(transition.trajectory_id)
        else:
            self._traces[transition.trajectory_id] = traces
            self._trace_decays[transition.trajectory_id] = (
                self.discount * self.trace_lambda
            ) ** transition.decision_steps
        return {
            "updated": 1.0,
            "loss": float((0.5 * delta.square()).item()),
            "delta": float(delta.item()),
            "target": float(target.item()),
            self.value_metric: float(value.detach().item()),
            "trace_norm": float(torch.stack([trace.norm() for trace in traces]).norm().item()),
            "gradient_norm": gradient_norm,
        }

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["trace_lambda"] = self.trace_lambda
        state["traces"] = {
            key: [trace.detach().clone() for trace in traces]
            for key, traces in self._traces.items()
        }
        state["trace_decays"] = dict(self._trace_decays)
        return state

    def load_state_dict(self, state: dict[str, Any]):
        traces = {}
        for key, saved in state["traces"].items():
            if len(saved) != len(self.parameters) or any(
                trace.shape != parameter.shape for trace, parameter in zip(saved, self.parameters)
            ):
                raise ValueError("Checkpoint eligibility traces do not match model parameters")
            traces[key] = [
                trace.detach().to(device=parameter.device, dtype=parameter.dtype).clone()
                for trace, parameter in zip(saved, self.parameters)
            ]
        super().load_state_dict(state)
        self.trace_lambda = state["trace_lambda"]
        self._traces = traces
        self._trace_decays = dict(state["trace_decays"])
