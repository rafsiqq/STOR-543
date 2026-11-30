# builtin
from copy import deepcopy
from math import isfinite
from typing import Any

# external
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import Adam, Optimizer

# internal
from src.rl.experience import LearningTransition, TransitionReplayBuffer
from src.rl.learn.learner import Learner
from src.rl.models import Prediction


class DQN(Learner):
    def __init__(
        self,
        model: nn.Module,
        *,
        discount: float = 0.99,
        learning_rate: float = 1e-3,
        batch_size: int = 32,
        buffer_capacity: int = 50000,
        warmup_transitions: int = 2000,
        update_every: int = 4,
        target_update_interval: int = 500,
        max_grad_norm: float | None = 10.0,
        bootstrap_on_truncation: bool = True,
        seed: int | None = None,
        optimizer: Optimizer | None = None,
        double_q: bool = False,
        target_clip: float | None = None,
    ):
        integer_options = {
            "batch_size": batch_size,
            "buffer_capacity": buffer_capacity,
            "warmup_transitions": warmup_transitions,
            "update_every": update_every,
            "target_update_interval": target_update_interval,
        }
        if any(type(value) is not int or value < 1 for value in integer_options.values()):
            raise ValueError("DQN integer settings must be positive integers")
        if not batch_size <= warmup_transitions <= buffer_capacity:
            raise ValueError(
                "DQN settings must satisfy batch_size <= warmup_transitions <= buffer_capacity"
            )
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer or null")
        if type(double_q) is not bool:
            raise ValueError("double_q must be a boolean")
        self._validate_target_clip(target_clip)

        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        selected_optimizer = optimizer if optimizer is not None else Adam(parameters, lr=learning_rate)
        super().__init__(
            model,
            discount=discount,
            learning_rate=learning_rate,
            optimizer=selected_optimizer,
            max_grad_norm=max_grad_norm,
            bootstrap_on_truncation=bootstrap_on_truncation,
        )
        self.target_model = deepcopy(model)
        self.target_model.requires_grad_(False)
        self.target_model.eval()
        self.replay = TransitionReplayBuffer(buffer_capacity)
        self.sampler = torch.Generator(device="cpu")
        if seed is None:
            self.sampler.seed()
        else:
            self.sampler.manual_seed(seed)
        self.batch_size = batch_size
        self.buffer_capacity = buffer_capacity
        self.warmup_transitions = warmup_transitions
        self.update_every = update_every
        self.target_update_interval = target_update_interval
        self.double_q = double_q
        self.target_clip = target_clip
        self._stored = 0
        self._gradient_steps = 0

    def update(self, transition: LearningTransition) -> dict[str, float]:
        if not self._check_transition(transition):
            return {"updated": 0.0}
        bootstrap = self._should_bootstrap(transition)
        next_mask = transition.next_legal_mask
        if bootstrap:
            if (
                not isinstance(next_mask, Tensor)
                or next_mask.ndim != 1
                or next_mask.dtype != torch.bool
                or next_mask.shape != transition.legal_mask.shape
                or not next_mask.any().item()
            ):
                raise ValueError("Bootstrapping transitions require a nonempty next legal mask")
        elif next_mask is not None and (
            not isinstance(next_mask, Tensor)
            or next_mask.ndim != 1
            or next_mask.dtype != torch.bool
            or next_mask.shape != transition.legal_mask.shape
        ):
            raise ValueError("Next legal mask must match the current legal mask")

        self.replay.add(transition)
        self._mark_consumed(transition)
        self._stored += 1
        if (
            len(self.replay) < self.warmup_transitions
            or (self._stored - self.warmup_transitions) % self.update_every != 0
        ):
            return {"updated": 0.0, "buffer_size": float(len(self.replay))}
        return self._update_batch()

    def _update_batch(self) -> dict[str, float]:
        batch = self.replay.sample(self.batch_size, self.sampler)
        parameter = next(self.model.parameters())
        batch = {
            key: value.to(device=parameter.device, dtype=(
                parameter.dtype if key in ("observation", "next_observation", "reward")
                else value.dtype
            ))
            for key, value in batch.items()
        }
        self.model.train()
        prediction: Prediction = self.model(batch["observation"])
        if (
            prediction.action_values is None
            or prediction.action_values.ndim != 2
            or prediction.action_values.shape[1] != batch["legal_mask"].shape[1]
        ):
            raise ValueError("DQN model must return batched action values")
        q_values = prediction.action_values.gather(1, batch["action_index"].unsqueeze(1)).squeeze(1)

        bootstrap = ~batch["terminated"] & (
            ~batch["truncated"] | self.bootstrap_on_truncation
        )
        self.target_model.eval()
        with torch.no_grad():
            next_prediction: Prediction = self.target_model(batch["next_observation"])
            if (
                next_prediction.action_values is None
                or next_prediction.action_values.ndim != 2
                or next_prediction.action_values.shape[1] != batch["next_legal_mask"].shape[1]
            ):
                raise ValueError("DQN target model must return batched action values")
            if self.double_q:
                online_prediction: Prediction = self.model(batch["next_observation"])
                if (
                    online_prediction.action_values is None
                    or online_prediction.action_values.ndim != 2
                    or online_prediction.action_values.shape[1] != batch["next_legal_mask"].shape[1]
                ):
                    raise ValueError("Double DQN model must return batched action values")
                best_actions = online_prediction.action_values.masked_fill(
                    ~batch["next_legal_mask"], -torch.inf
                ).argmax(dim=1, keepdim=True)
                next_values = next_prediction.action_values.gather(
                    1, best_actions
                ).squeeze(1)
            else:
                next_values = next_prediction.action_values.masked_fill(
                    ~batch["next_legal_mask"], -torch.inf
                ).max(dim=1).values
            next_values = torch.where(bootstrap, next_values, torch.zeros_like(next_values))
            targets = batch["reward"] + self.discount ** batch["decision_steps"] * next_values
            target_clamped = torch.zeros((), device=targets.device)
            if self.target_clip is not None:
                target_clamped = (targets.abs() > self.target_clip).float().mean()
                targets = targets.clamp(-self.target_clip, self.target_clip)

        loss = F.smooth_l1_loss(q_values, targets)
        gradient_norm = self._apply_loss(loss)
        self._gradient_steps += 1
        if self._gradient_steps % self.target_update_interval == 0:
            self.target_model.load_state_dict(self.model.state_dict())
            self.target_model.eval()
        return {
            "updated": 1.0,
            "loss": float(loss.detach().item()),
            "q_value": float(q_values.detach().mean().item()),
            "target": float(targets.mean().item()),
            "gradient_norm": gradient_norm,
            "buffer_size": float(len(self.replay)),
            "target_clamped": float(target_clamped.item()),
        }

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state.update({
            "target_model": self.target_model.state_dict(),
            "replay": self.replay.state_dict(),
            "sampler_state": self.sampler.get_state(),
            "stored": self._stored,
            "gradient_steps": self._gradient_steps,
            "batch_size": self.batch_size,
            "buffer_capacity": self.buffer_capacity,
            "warmup_transitions": self.warmup_transitions,
            "update_every": self.update_every,
            "target_update_interval": self.target_update_interval,
            "double_q": self.double_q,
            "target_clip": self.target_clip,
        })
        return state

    def load_state_dict(self, state: dict[str, Any]):
        if state.get("buffer_capacity") != self.buffer_capacity:
            raise ValueError("Checkpoint replay capacity does not match")
        double_q = state.get("double_q", False)
        if type(double_q) is not bool:
            raise ValueError("Invalid DQN checkpoint double_q")
        target_clip = state.get("target_clip")
        self._validate_target_clip(target_clip)
        if double_q != self.double_q:
            raise ValueError("Checkpoint Double DQN setting does not match")
        if target_clip != self.target_clip:
            raise ValueError("Checkpoint target_clip setting does not match")
        restored = {
            name: state.get(name)
            for name in (
                "batch_size", "buffer_capacity", "warmup_transitions",
                "update_every", "target_update_interval",
            )
        }
        if any(type(value) is not int or value < 1 for value in restored.values()):
            raise ValueError("Invalid DQN checkpoint hyperparameters")
        if not restored["batch_size"] <= restored["warmup_transitions"] <= restored["buffer_capacity"]:
            raise ValueError("Invalid DQN checkpoint replay settings")
        stored = state.get("stored")
        gradient_steps = state.get("gradient_steps")
        replay_state = state.get("replay")
        replay_size = replay_state.get("size") if isinstance(replay_state, dict) else None
        if type(stored) is not int or stored < 0:
            raise ValueError("Invalid DQN checkpoint stored")
        if type(gradient_steps) is not int or gradient_steps < 0:
            raise ValueError("Invalid DQN checkpoint gradient_steps")
        if type(replay_size) is not int or stored < replay_size:
            raise ValueError("DQN checkpoint stored count is smaller than the replay buffer")

        self.replay.load_state_dict(replay_state)
        super().load_state_dict(state)
        self.target_model.load_state_dict(state["target_model"], strict=True)
        self.target_model.requires_grad_(False)
        self.target_model.eval()
        self.sampler.set_state(state["sampler_state"])
        self.batch_size = restored["batch_size"]
        self.buffer_capacity = restored["buffer_capacity"]
        self.warmup_transitions = restored["warmup_transitions"]
        self.update_every = restored["update_every"]
        self.target_update_interval = restored["target_update_interval"]
        self._stored = stored
        self._gradient_steps = gradient_steps

    @staticmethod
    def _validate_target_clip(target_clip: float | None):
        if target_clip is not None and (
            isinstance(target_clip, bool)
            or not isinstance(target_clip, (int, float))
            or not isfinite(target_clip)
            or target_clip <= 0
        ):
            raise ValueError("target_clip must be finite and positive or null")
