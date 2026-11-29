# builtin

# external
import torch
from torch import Tensor, nn

# internal
from src.game.constants import POLICY_OUT_DIM
from src.game.models.cnn import CNNBackbone
from src.game.models.feedforward import FeedforwardBackbone


class RoleModel(nn.Module):
    def __init__(self, family: str, settings: dict, *, device=None, dtype=torch.float32):
        super().__init__()
        if family not in ("cnn", "feedforward"):
            raise ValueError("model must be 'cnn' or 'feedforward'")
        backbone_type = CNNBackbone if family == "cnn" else FeedforwardBackbone
        self.backbone = backbone_type(settings, device=device, dtype=dtype)
        options = {"device": device, "dtype": dtype}
        if family == "cnn" and self.role != "value":
            self.head = nn.Sequential(
                nn.Conv2d(self.backbone.output_dim, 1, 1, **options), nn.Flatten(start_dim=1),
            )
        else:
            output_dim = 1 if self.role == "value" else POLICY_OUT_DIM
            projection = nn.Linear(self.backbone.output_dim, output_dim, **options)
            self.head = (
                nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(start_dim=1), projection)
                if family == "cnn" else projection
            )

    def forward(self, observations: Tensor) -> Tensor:
        output = self.head(self.backbone(observations))
        return output.squeeze(-1) if self.role == "value" else output


class ValueModel(RoleModel):
    role = "value"


class ActionValueModel(RoleModel):
    role = "action_value"


class PolicyModel(RoleModel):
    role = "policy"
