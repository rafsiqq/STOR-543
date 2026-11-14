# builtin

# external
from torch import Tensor

# internal
from src.rl.models import Prediction


def state_value(prediction: Prediction) -> Tensor:
    if prediction.values is None or prediction.values.shape != (1,):
        raise ValueError("State-value learning requires state values shaped [1]")
    return prediction.values[0]


def selected_action_value(prediction: Prediction, action_index: int) -> Tensor:
    values = prediction.action_values
    if values is None or values.ndim != 2 or values.shape[0] != 1:
        raise ValueError("Action-value learning requires action values shaped [1, actions]")
    if not 0 <= action_index < values.shape[1]:
        raise ValueError("Action index is out of bounds")
    return values[0, action_index]

