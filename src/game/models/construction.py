# builtin

# external

# internal
from src.game.constants import BOARD_SIZE
from src.game.models.linear import GameLinearModel


def model_spec(algorithm: str) -> dict:
    if algorithm not in ("actor_critic", "sarsa", "td_lambda"):
        raise ValueError("algorithm must be 'actor_critic', 'sarsa', or 'td_lambda'")
    heads = {"actor_critic": ["policy", "value"], "sarsa": ["action_value"], "td_lambda": ["value"]}
    return {
        "architecture": "linear",
        "board_size": BOARD_SIZE,
        "observation": "own_opponent_v1",
        "heads": heads[algorithm],
    }


def build_model(algorithm: str, *, device: str = "cpu") -> GameLinearModel:
    model_spec(algorithm)
    return GameLinearModel(
        policy=algorithm == "actor_critic",
        value=algorithm in ("actor_critic", "td_lambda"),
        action_value=algorithm == "sarsa",
        device=device,
    )
