# builtin

# external

# internal
from src.game.constants import BOARD_SIZE
from src.game.models.conv import GameConvQModel
from src.game.models.linear import GameLinearModel


def model_spec(algorithm: str) -> dict:
    if algorithm == "dqn":
        return {
            "architecture": "conv_q",
            "board_size": BOARD_SIZE,
            "observation": "own_opponent_v1",
            "heads": ["action_value"],
            "channels": 32,
            "layers": 4,
        }
    if algorithm not in ("actor_critic", "sarsa", "td_lambda", "sarsa_lambda", "ppo"):
        raise ValueError(
            "algorithm must be 'actor_critic', 'sarsa', 'td_lambda', 'sarsa_lambda', 'dqn', or 'ppo'"
        )
    heads = {
        "actor_critic": ["policy", "value"],
        "sarsa": ["action_value"],
        "td_lambda": ["value"],
        "sarsa_lambda": ["action_value"],
        "ppo": ["policy", "value"],
    }
    return {
        "architecture": "linear",
        "board_size": BOARD_SIZE,
        "observation": "own_opponent_v1",
        "heads": heads[algorithm],
    }


def build_model(
    algorithm: str, *, device: str = "cpu"
) -> GameLinearModel | GameConvQModel:
    model_spec(algorithm)
    if algorithm == "dqn":
        return GameConvQModel(device=device)
    return GameLinearModel(
        policy=algorithm in ("actor_critic", "ppo"),
        value=algorithm in ("actor_critic", "td_lambda", "ppo"),
        action_value=algorithm in ("sarsa", "sarsa_lambda"),
        device=device,
    )
