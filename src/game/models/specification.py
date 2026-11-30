# builtin
from copy import deepcopy

# external

# internal
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM, POLICY_OUT_DIM


ROLES = ("value", "action_value", "policy")
METHOD_ROLES = {
    "td_lambda": ("value",),
    "sarsa": ("action_value",),
    "sarsa_lambda": ("action_value",),
    "dqn": ("action_value",),
    "actor_critic": ("policy", "value"),
    "alphazero": ("policy", "value"),
    "ppo": ("policy", "value"),
    "klent": ("policy", "action_value"),
}
SPEC_VERSION = 1


def required_roles(algorithm: str) -> tuple[str, ...]:
    if not isinstance(algorithm, str) or algorithm not in METHOD_ROLES:
        raise ValueError(f"Unknown algorithm: {algorithm!r}")
    return METHOD_ROLES[algorithm]


def validate_backbone(family: str, settings: dict) -> dict:
    if family == "resnet":
        if not isinstance(settings, dict) or settings.keys() != {"channels", "blocks"}:
            raise ValueError("resnet settings must contain exactly channels and blocks")
        if any(type(n) is not int or n < 1 for n in settings.values()):
            raise ValueError("channels and blocks must be positive integers")
        return deepcopy(settings)
    if not isinstance(family, str) or family not in ("cnn", "feedforward"):
        raise ValueError("model must be 'resnet' or 'feedforward' (cnn is checkpoint compatibility only)")
    dimensions = "channels" if family == "cnn" else "hidden_dims"
    keys = {dimensions, "activation"} | ({"kernel_size"} if family == "cnn" else set())
    if not isinstance(settings, dict) or settings.keys() != keys:
        raise ValueError(f"{family} settings must contain exactly {sorted(keys)}")
    widths = settings[dimensions]
    if not isinstance(widths, list) or not widths or any(type(n) is not int or n < 1 for n in widths):
        raise ValueError(f"{dimensions} must be a nonempty list of positive integers")
    if settings["activation"] not in ("relu", "tanh", "gelu"):
        raise ValueError("activation must be 'relu', 'tanh', or 'gelu'")
    if family == "cnn":
        kernel = settings["kernel_size"]
        if type(kernel) is not int or kernel < 1 or kernel % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
    return deepcopy(settings)


def resolved_spec(roles, family: str, settings: dict) -> dict:
    if (
        not isinstance(roles, (list, tuple)) or not roles
        or any(not isinstance(role, str) or role not in ROLES for role in roles)
        or len(set(roles)) != len(roles)
    ):
        raise ValueError("roles must be distinct value, action_value, or policy names")
    return {
        "version": SPEC_VERSION,
        **({"residual": {"kernel_size": 3, "activation": "relu", "normalization": "groupnorm_8_if_divisible_else_1", "input_planes": 4}} if family == "resnet" else {}),
        "family": family,
        "backbone": validate_backbone(family, settings),
        "roles": list(roles),
        "shared_weights": False,
        "board_size": BOARD_SIZE,
        "input_dim": MODEL_IN_DIM,
        "observation": "own_opponent_next_turn_v1",
        "heads": {
            role: {
                "type": "pooled_linear" if family in ("cnn", "resnet") and role == "value"
                else "spatial" if family in ("cnn", "resnet") else "linear",
                "output_dim": 1 if role == "value" else POLICY_OUT_DIM,
            }
            for role in roles
        },
    }


def validate_spec(spec: dict, *, algorithm: str | None = None) -> dict:
    if not isinstance(spec, dict) or type(spec.get("version")) is not int or spec["version"] != SPEC_VERSION:
        raise ValueError("Incompatible or legacy model specification; start a new training run")
    expected = resolved_spec(spec.get("roles"), spec.get("family"), spec.get("backbone"))
    if spec != expected or spec.get("shared_weights") is not False:
        raise ValueError("Incompatible model specification")
    if algorithm is not None and set(spec["roles"]) != set(required_roles(algorithm)):
        raise ValueError("Model roles do not match the algorithm")
    return expected
