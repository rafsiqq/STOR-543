# builtin

# external
import torch

# internal
from src.game.models import legacy
from src.game.constants import MODEL_IN_DIM
from src.game.models.config import load_backbone_config
from src.game.models.model import GameModel
from src.game.models.specification import required_roles, resolved_spec, validate_spec


def model_spec(algorithm: str, family: str | None = None, **options) -> dict:
    if family is None:
        spec = legacy.model_spec("actor_critic" if algorithm == "alphazero" else algorithm, **options)
        if algorithm == "alphazero":
            spec |= {"observation": "own_opponent_next_turn_v1", "input_dim": MODEL_IN_DIM}
        return spec
    if options:
        raise ValueError("Standardized models use configs/models settings, not model_kwargs")
    return resolved_spec(required_roles(algorithm), family, load_backbone_config(family))


def build_model(
    algorithm: str, family: str | None = None, *, device: str = "cpu", dtype=torch.float32, **options,
) -> torch.nn.Module:
    return build_checkpoint_model(model_spec(algorithm, family, **options), algorithm=algorithm, device=device, dtype=dtype)


def build_from_spec(spec: dict, *, algorithm: str | None = None, device="cpu", dtype=torch.float32) -> GameModel:
    return GameModel(validate_spec(spec, algorithm=algorithm), device=device, dtype=dtype)


def build_checkpoint_model(spec: dict, *, algorithm: str, device="cpu", dtype=torch.float32) -> torch.nn.Module:
    if not isinstance(spec, dict) or "version" in spec:
        return build_from_spec(spec, algorithm=algorithm, device=device, dtype=dtype)
    if spec != model_spec(algorithm, **legacy.spec_options(spec)):
        raise ValueError("Incompatible or legacy model specification")
    model = legacy.build_model(
        "actor_critic" if algorithm == "alphazero" else algorithm,
        device=device, **legacy.spec_options(spec),
    ).to(dtype=dtype)
    model.spec = spec.copy()
    return model
