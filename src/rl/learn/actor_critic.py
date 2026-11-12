# builtin
from collections.abc import Hashable
from typing import Any

# external
from torch import Tensor, nn
from torch.optim import Optimizer

# internal
from src.rl.agent.selection.masking import masked_scores
from src.rl.experience import LearningTransition
from src.rl.learn.learner import Learner
from src.rl.models import Prediction


def state_value(prediction: Prediction) -> Tensor:
    if prediction.values is None or prediction.values.shape != (1,):
        raise ValueError("Actor-critic requires state values shaped [1]")
    return prediction.values[0]


class OneStepActorCritic(Learner):
    def __init__(
        self,
        model: nn.Module,
        *,
        discount: float = 0.99,
        learning_rate: float = 0.02,
        optimizer: Optimizer | None = None,
        max_grad_norm: float | None = None,
        bootstrap_on_truncation: bool = True,
        value_loss_weight: float = 1.0,
    ):
        super().__init__(
            model,
            discount=discount,
            learning_rate=learning_rate,
            optimizer=optimizer,
            max_grad_norm=max_grad_norm,
            bootstrap_on_truncation=bootstrap_on_truncation,
        )
        if not 0.0 < value_loss_weight < float("inf"):
            raise ValueError("Value loss weight must be finite and positive")
        self.value_loss_weight = value_loss_weight
        self._policy_discounts: dict[Hashable, float] = {}

    def reset(self):
        super().reset()
        self._policy_discounts.clear()

    def update(self, transition: LearningTransition) -> dict[str, float]:
        if not self._check_transition(transition):
            return {"updated": 0.0}
        self.model.train()
        prediction = self.model(transition.observation)
        value = state_value(prediction)
        if prediction.policy_logits is None:
            raise ValueError("Actor-critic requires policy logits")
        logits = masked_scores(prediction.policy_logits, transition.legal_mask)
        index = transition.action_index
        if not 0 <= index < logits.numel() or not transition.legal_mask[index].item():
            raise ValueError("Actor-critic action must be legal")
        log_probability = logits.log_softmax(dim=-1)[index]
        target = value.new_tensor(transition.reward)
        if self._should_bootstrap(transition):
            next_prediction = self._bootstrap_prediction(transition.next_observation)
            target = target + self.discount ** transition.decision_steps * state_value(next_prediction).detach()
        delta = target - value
        policy_discount = self._policy_discounts.get(transition.trajectory_id, 1.0)
        policy_loss = -policy_discount * delta.detach() * log_probability
        value_loss = 0.5 * delta.square()
        loss = policy_loss + self.value_loss_weight * value_loss
        gradient_norm = self._apply_loss(loss)
        self._mark_consumed(transition)
        if transition.terminated or transition.truncated:
            self._policy_discounts.pop(transition.trajectory_id, None)
        else:
            self._policy_discounts[transition.trajectory_id] = (
                policy_discount * self.discount ** transition.decision_steps
            )
        return {
            "updated": 1.0,
            "loss": float(loss.detach().item()),
            "policy_loss": float(policy_loss.detach().item()),
            "value_loss": float(value_loss.detach().item()),
            "delta": float(delta.detach().item()),
            "target": float(target.item()),
            "value": float(value.detach().item()),
            "policy_discount": policy_discount,
            "gradient_norm": gradient_norm,
        }

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["value_loss_weight"] = self.value_loss_weight
        state["policy_discounts"] = dict(self._policy_discounts)
        return state

    def load_state_dict(self, state: dict[str, Any]):
        super().load_state_dict(state)
        self.value_loss_weight = state["value_loss_weight"]
        self._policy_discounts = dict(state["policy_discounts"])
