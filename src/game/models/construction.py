# builtin

# external
from torch import nn

# internal
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM
from src.game.models.conv import GameConvQModel
from src.game.models.conv_policy_q import GameConvPolicyQModel
from src.game.models.linear import GameLinearModel
from src.game.models.resnet import GameResidualModel
from src.game.models.restnet import GameResTNetModel


HEADS = {
    "actor_critic": ["policy", "value"],
    "sarsa": ["action_value"],
    "td_lambda": ["value"],
    "sarsa_lambda": ["action_value"],
    "dqn": ["action_value"],
    "ppo": ["policy", "value"],
    "klent": ["policy", "action_value"],
}
DEFAULT_ARCHITECTURES = {"dqn": "conv_q", "klent": "conv_policy_q"}
ARCHITECTURE_OPTIONS = {
    "resnet": {"channels": 32, "blocks": 2},
    "restnet": {"channels": 32, "blocks": 2, "layers": 1, "attention_heads": 4},
}


def model_spec(algorithm: str, *, architecture: str | None = None, **options) -> dict:
    if algorithm not in HEADS:
        raise ValueError(
            "algorithm must be 'actor_critic', 'sarsa', 'td_lambda', 'sarsa_lambda', 'dqn', 'ppo', or 'klent'"
        )
    if architecture is None:
        architecture = DEFAULT_ARCHITECTURES.get(algorithm, "linear")
    spec = {
        "architecture": architecture,
        "board_size": BOARD_SIZE,
        "observation": "own_opponent_v1",
        "heads": list(HEADS[algorithm]),
    }
    if algorithm == "klent":
        spec |= {"observation": "own_opponent_next_turn_v1", "input_dim": MODEL_IN_DIM}
    if architecture in ARCHITECTURE_OPTIONS:
        defaults = ARCHITECTURE_OPTIONS[architecture]
        if unknown := options.keys() - defaults.keys():
            raise ValueError(f"Unknown {architecture} options: {sorted(unknown)}")
        sizes = defaults | options
        if any(type(size) is not int or size < 1 for size in sizes.values()):
            raise ValueError(f"{architecture} options must be positive integers")
        if sizes["channels"] % sizes.get("attention_heads", 1):
            raise ValueError("channels must be divisible by attention_heads")
        return spec | sizes
    if options:
        raise ValueError(f"The {architecture} architecture takes no options")
    if architecture == "conv_q":
        if HEADS[algorithm] != ["action_value"]:
            raise ValueError("The conv_q architecture supports only action-value algorithms")
        return spec | {"channels": 32, "layers": 4}
    if architecture == "conv_policy_q":
        if HEADS[algorithm] != ["policy", "action_value"]:
            raise ValueError("The conv_policy_q architecture supports only policy/action-value algorithms")
        return spec | {"channels": 32, "layers": 4}
    if architecture != "linear":
        raise ValueError("architecture must be 'linear', 'conv_q', 'conv_policy_q', 'resnet', or 'restnet'")
    return spec


def spec_options(spec: dict) -> dict:
    if not isinstance(spec, dict):
        raise ValueError("Checkpoint model spec must be a mapping")
    names = ("architecture", *ARCHITECTURE_OPTIONS.get(spec.get("architecture"), ()))
    return {name: spec[name] for name in names if name in spec}


def build_model(
    algorithm: str, *, device: str = "cpu", architecture: str | None = None, **options
) -> nn.Module:
    spec = model_spec(algorithm, architecture=architecture, **options)
    heads = {name: name in spec["heads"] for name in ("policy", "value", "action_value")}
    if spec["architecture"] == "conv_policy_q":
        return GameConvPolicyQModel(device=device)
    if spec["architecture"] == "conv_q":
        return GameConvQModel(device=device)
    if spec["architecture"] in ARCHITECTURE_OPTIONS:
        model_type = GameResTNetModel if spec["architecture"] == "restnet" else GameResidualModel
        sizes = {name: spec[name] for name in ARCHITECTURE_OPTIONS[spec["architecture"]]}
        return model_type(**heads, **sizes, device=device)
    return GameLinearModel(**heads, device=device)
