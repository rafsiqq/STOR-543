# builtin

# external

# internal
from src.rl.experience import LearningTransition
from src.rl.learn.learner import Learner
from src.rl.learn.predictions import selected_action_value


def sarsa_bootstrap_ready(transition: LearningTransition, bootstrap: bool) -> bool:
    if not bootstrap or transition.next_action_index is not None:
        return True
    if transition.truncated:
        raise ValueError(
            "SARSA truncation bootstrapping requires a next action; "
            "supply one explicitly or disable bootstrap_on_truncation"
        )
    return False


class OneStepSARSA(Learner):
    def update(self, transition: LearningTransition) -> dict[str, float]:
        if not self._check_transition(transition):
            return {"updated": 0.0}
        bootstrap = self._should_bootstrap(transition)
        if not sarsa_bootstrap_ready(transition, bootstrap):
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
