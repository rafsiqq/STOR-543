# builtin

# external
import torch
from torch import Tensor, nn

# internal
from src.game.constants import MODEL_IN_DIM, POLICY_OUT_DIM
from src.rl.models import Prediction


class GameLinearModel(nn.Module):
    def __init__(
        self,
        *,
        policy: bool = False,
        value: bool = False,
        action_value: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if not any((policy, value, action_value)):
            raise ValueError("A model requires at least one prediction head")
        if not dtype.is_floating_point:
            raise ValueError("Model parameters require a floating-point dtype")
        options = {"device": device, "dtype": dtype}
        self.policy_head = nn.Linear(MODEL_IN_DIM, POLICY_OUT_DIM, **options) if policy else None
        self.value_head = nn.Linear(MODEL_IN_DIM, 1, **options) if value else None
        self.q_head = nn.Linear(MODEL_IN_DIM, POLICY_OUT_DIM, **options) if action_value else None

    def forward(self, observations: Tensor) -> Prediction:
        if observations.ndim != 2 or observations.shape[1] != MODEL_IN_DIM:
            raise ValueError(f"Expected observations shaped [batch, {MODEL_IN_DIM}]")
        return Prediction(
            policy_logits=self.policy_head(observations) if self.policy_head is not None else None,
            values=self.value_head(observations).squeeze(-1) if self.value_head is not None else None,
            action_values=self.q_head(observations) if self.q_head is not None else None,
        )
