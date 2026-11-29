# builtin

# external
import torch

# internal
from src.game.models.config import load_backbone_config
from src.game.models.model import GameModel
from src.game.models.specification import required_roles, resolved_spec, validate_spec


def model_spec(algorithm: str, family: str) -> dict:
    return resolved_spec(required_roles(algorithm), family, load_backbone_config(family))


def build_model(
    algorithm: str, family: str, *, device: str = "cpu", dtype=torch.float32,
) -> GameModel:
    return build_from_spec(model_spec(algorithm, family), device=device, dtype=dtype)


def build_from_spec(spec: dict, *, algorithm: str | None = None, device="cpu", dtype=torch.float32) -> GameModel:
    return GameModel(validate_spec(spec, algorithm=algorithm), device=device, dtype=dtype)
