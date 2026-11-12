# builtin

# external

# internal
from src.game.constants import BOARD_SIZE
from src.game.models.linear import GameLinearModel


def model_spec(algorithm: str) -> dict:
    if algorithm not in ("actor_critic", "sarsa"):
        raise ValueError("algorithm must be 'actor_critic' or 'sarsa'")
    return {
        "architecture": "linear",
        "board_size": BOARD_SIZE,
        "observation": "own_opponent_v1",
        "heads": ["policy", "value"] if algorithm == "actor_critic" else ["action_value"],
    }


def build_model(algorithm: str, *, device: str = "cpu") -> GameLinearModel:
    model_spec(algorithm)
    return GameLinearModel(
        policy=algorithm == "actor_critic",
        value=algorithm == "actor_critic",
        action_value=algorithm == "sarsa",
        device=device,
    )
