# builtin

# external
from torch import Tensor

# internal
from src.rl.experience import LearningTransition
from src.rl.learn.predictions import selected_action_value
from src.rl.learn.sarsa import sarsa_bootstrap_ready
from src.rl.learn.traces import TraceLearner
from src.rl.models import Prediction


class SARSALambda(TraceLearner):
    value_metric = "q_value"

    def _ready(self, transition: LearningTransition) -> bool:
        return sarsa_bootstrap_ready(transition, self._should_bootstrap(transition))

    def _current_value(self, prediction: Prediction, transition: LearningTransition) -> Tensor:
        return selected_action_value(prediction, transition.action_index)

    def _next_value(self, prediction: Prediction, transition: LearningTransition) -> Tensor:
        return selected_action_value(prediction, transition.next_action_index)
