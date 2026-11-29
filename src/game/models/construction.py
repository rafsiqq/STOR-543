# builtin

# external
from torch import nn

# internal
from src.game.constants import BOARD_SIZE
from src.game.models.conv import GameConvQModel
from src.game.models.linear import GameLinearModel
from src.game.models.resnet import GameResidualModel


HEADS = {
    "actor_critic": ["policy", "value"],
    "sarsa": ["action_value"],
    "td_lambda": ["value"],
    "sarsa_lambda": ["action_value"],
    "dqn": ["action_value"],
    "ppo": ["policy", "value"],
}
DEFAULT_ARCHITECTURES = {"dqn": "conv_q"}
RESNET_DEFAULTS = {"channels": 32, "blocks": 2}


def model_spec(algorithm: str, *, architecture: str | None = None, **options) -> dict:
    if algorithm not in HEADS:
        raise ValueError(
            "algorithm must be 'actor_critic', 'sarsa', 'td_lambda', 'sarsa_lambda', 'dqn', or 'ppo'"
        )
    if architecture is None:
        architecture = DEFAULT_ARCHITECTURES.get(algorithm, "linear")
    spec = {
        "architecture": architecture,
        "board_size": BOARD_SIZE,
        "observation": "own_opponent_v1",
        "heads": list(HEADS[algorithm]),
    }
    if architecture == "resnet":
        if unknown := options.keys() - RESNET_DEFAULTS.keys():
            raise ValueError(f"Unknown resnet options: {sorted(unknown)}")
        sizes = RESNET_DEFAULTS | options
        if any(type(size) is not int or size < 1 for size in sizes.values()):
            raise ValueError("resnet channels and blocks must be positive integers")
        return spec | sizes
    if options:
        raise ValueError(f"The {architecture} architecture takes no options")
    if architecture == "conv_q":
        if HEADS[algorithm] != ["action_value"]:
            raise ValueError("The conv_q architecture supports only action-value algorithms")
        return spec | {"channels": 32, "layers": 4}
    if architecture != "linear":
        raise ValueError("architecture must be 'linear', 'conv_q', or 'resnet'")
    return spec


def spec_options(spec: dict) -> dict:
    if not isinstance(spec, dict):
        raise ValueError("Checkpoint model spec must be a mapping")
    names = ("architecture", *RESNET_DEFAULTS) if spec.get("architecture") == "resnet" else ("architecture",)
    return {name: spec[name] for name in names if name in spec}


def build_model(
    algorithm: str, *, device: str = "cpu", architecture: str | None = None, **options
) -> nn.Module:
    spec = model_spec(algorithm, architecture=architecture, **options)
    heads = {name: name in spec["heads"] for name in ("policy", "value", "action_value")}
    if spec["architecture"] == "conv_q":
        return GameConvQModel(device=device)
    if spec["architecture"] == "resnet":
        return GameResidualModel(**heads, channels=spec["channels"], blocks=spec["blocks"], device=device)
    return GameLinearModel(**heads, device=device)
