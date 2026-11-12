# builtin

# external
from torch import Tensor

# internal
from src.rl.experience import LearningTransition
from src.rl.learn.learner import Learner
from src.rl.models import Prediction


def selected_action_value(prediction: Prediction, action_index: int) -> Tensor:
    values = prediction.action_values
    if values is None or values.ndim != 2 or values.shape[0] != 1:
        raise ValueError("SARSA requires action values shaped [1, actions]")
    if not 0 <= action_index < values.shape[1]:
        raise ValueError("Action index is out of bounds")
    return values[0, action_index]


class OneStepSARSA(Learner):
    def update(self, transition: LearningTransition) -> dict[str, float]:
        if not self._check_transition(transition):
            return {"updated": 0.0}
        bootstrap = self._should_bootstrap(transition)
        if bootstrap and transition.next_action_index is None:
            if transition.truncated:
                raise ValueError(
                    "SARSA truncation bootstrapping requires a next action; "
                    "supply one explicitly or disable bootstrap_on_truncation"
                )
            return {"updated": 0.0, "waiting_for_next_action": 1.0}

        self.model.train()
        prediction = self.model(transition.observation)
        value = selected_action_value(prediction, transition.action_index)
        target = value.new_tensor(transition.reward)
        if bootstrap:
            next_prediction = self._bootstrap_prediction(transition.next_observation)
            next_value = selected_action_value(next_prediction, transition.next_action_index).detach()
            target = target + self.discount ** transition.decision_steps * next_value
        delta = target - value
        loss = 0.5 * delta.square()
        gradient_norm = self._apply_loss(loss)
        self._mark_consumed(transition)
        return {
            "updated": 1.0,
            "loss": float(loss.detach().item()),
            "delta": float(delta.detach().item()),
            "target": float(target.item()),
            "q_value": float(value.detach().item()),
            "gradient_norm": gradient_norm,
        }
