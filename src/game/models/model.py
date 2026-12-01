# builtin

# external
import torch
from torch import Tensor, nn

# internal
from src.game.models.roles import ActionValueModel, PolicyModel, ValueModel
from src.game.models.specification import validate_spec
from src.rl.models import Prediction


MODEL_TYPES = {"value": ValueModel, "action_value": ActionValueModel, "policy": PolicyModel}
PREDICTION_FIELDS = {"value": "values", "action_value": "action_values", "policy": "policy_logits"}


class GameModel(nn.Module):
    def __init__(self, spec: dict, *, device=None, dtype=torch.float32):
        super().__init__()
        self._spec = validate_spec(spec)
        self.models = nn.ModuleDict({
            role: MODEL_TYPES[role](self._spec["family"], self._spec["backbone"], device=device, dtype=dtype)
            for role in self._spec["roles"]
        })

    @property
    def spec(self) -> dict:
        return validate_spec(self._spec)

    def forward(self, observations: Tensor) -> Prediction:
        return Prediction(**{
            PREDICTION_FIELDS[role]: model(observations) for role, model in self.models.items()
        })
