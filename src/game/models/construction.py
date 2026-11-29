# builtin

# external
import torch

# internal
from src.game.constants import BOARD_SIZE
from src.game.models.conv import GameConvQModel
from src.game.models.linear import GameLinearModel
from src.game.models.config import load_backbone_config
from src.game.models.model import GameModel
from src.game.models.specification import required_roles, resolved_spec, validate_spec


def model_spec(algorithm: str, family: str | None = None) -> dict:
    if family is not None:
        return resolved_spec(required_roles(algorithm), family, load_backbone_config(family))
    if algorithm == "dqn":
        return {
            "architecture": "conv_q",
            "board_size": BOARD_SIZE,
            "observation": "own_opponent_v1",
            "heads": ["action_value"],
            "channels": 32,
            "layers": 4,
        }
    if algorithm not in ("actor_critic", "sarsa", "td_lambda", "sarsa_lambda"):
        raise ValueError(
            "algorithm must be 'actor_critic', 'sarsa', 'td_lambda', 'sarsa_lambda', or 'dqn'"
        )
    heads = {
        "actor_critic": ["policy", "value"],
        "sarsa": ["action_value"],
        "td_lambda": ["value"],
        "sarsa_lambda": ["action_value"],
    }
    return {
        "architecture": "linear",
        "board_size": BOARD_SIZE,
        "observation": "own_opponent_v1",
        "heads": heads[algorithm],
    }


def build_model(
    algorithm: str, family: str | None = None, *, device: str = "cpu", dtype=torch.float32,
) -> GameLinearModel | GameConvQModel | GameModel:
    if family is not None:
        return build_from_spec(model_spec(algorithm, family), device=device, dtype=dtype)
    model_spec(algorithm)
    if algorithm == "dqn":
        return GameConvQModel(device=device)
    return GameLinearModel(
        policy=algorithm == "actor_critic",
        value=algorithm in ("actor_critic", "td_lambda"),
        action_value=algorithm in ("sarsa", "sarsa_lambda"),
        device=device,
    )


def build_from_spec(spec: dict, *, algorithm: str | None = None, device="cpu", dtype=torch.float32) -> GameModel:
    return GameModel(validate_spec(spec, algorithm=algorithm), device=device, dtype=dtype)
