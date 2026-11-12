# builtin

# external
from torch import Tensor

# internal
from src.rl.experience import LearningTransition
from src.rl.learn.predictions import state_value
from src.rl.learn.traces import TraceLearner
from src.rl.models import Prediction


class TDLambda(TraceLearner):
    def _current_value(self, prediction: Prediction, transition: LearningTransition) -> Tensor:
        return state_value(prediction)

    def _next_value(self, prediction: Prediction, transition: LearningTransition) -> Tensor:
        return state_value(prediction)
