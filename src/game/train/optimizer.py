# builtin
from math import isfinite

# external
from torch.optim import Adam, AdamW, SGD

# internal


DEFAULTS = {
    "actor_critic": ("sgd", 0.02), "sarsa": ("sgd", 0.01),
    "td_lambda": ("sgd", 0.01), "sarsa_lambda": ("sgd", 0.01),
    "dqn": ("adam", 0.001), "ppo": ("adam", 0.0003),
    "klent": ("adam", 0.001), "alphazero": ("adamw", 0.001),
}


def configure_optimizer(model, algorithm: str, config: dict | None, learner_kwargs: dict | None):
    options = dict(learner_kwargs or {})
    if config is None and "version" not in model.spec:
        return options, None
    if config is not None and not isinstance(config, dict):
        raise ValueError("optimizer must be a mapping")
    owned = {"learning_rate", "weight_decay", "optimizer"}
    if config is not None and owned & options.keys():
        raise ValueError("Optimizer settings must not be duplicated in learner_kwargs")
    name, rate = DEFAULTS[algorithm]
    settings = {"name": name, "learning_rate": rate,
                "weight_decay": 0.0001 if algorithm == "alphazero" else 0.0}
    if config is None:
        settings.update({key: options.pop(key) for key in ("learning_rate", "weight_decay") if key in options})
        if "optimizer" in options:
            raise ValueError("Configure the optimizer through the optimizer block")
    settings.update(config or {})
    name = settings.pop("name")
    if not isinstance(name, str) or name not in ("sgd", "adam", "adamw"):
        raise ValueError("optimizer name must be sgd, adam, or adamw")
    allowed = {"learning_rate", "weight_decay"} | ({"momentum"} if name == "sgd" else {"betas", "eps"})
    if settings.keys() - allowed:
        raise ValueError("Unknown optimizer settings")
    for key, value in settings.items():
        if key == "betas":
            if not isinstance(value, (list, tuple)) or len(value) != 2 or any(
                isinstance(n, bool) or not isinstance(n, (int, float)) or not isfinite(n) or not 0 <= n < 1 for n in value
            ):
                raise ValueError("optimizer betas must contain two finite numbers in [0, 1)")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or (
            value <= 0 if key in ("learning_rate", "eps") else value < 0
        ):
            raise ValueError(f"Invalid optimizer {key}")
    if algorithm in ("td_lambda", "sarsa_lambda") and (
        name != "sgd" or settings.get("momentum", 0) != 0 or settings["weight_decay"] != 0
    ):
        raise ValueError("Trace learners require plain SGD without momentum or weight decay")
    arguments = dict(settings)
    arguments["lr"] = arguments.pop("learning_rate")
    if "betas" in arguments:
        arguments["betas"] = tuple(arguments["betas"])
    instance = {"sgd": SGD, "adam": Adam, "adamw": AdamW}[name](
        [parameter for parameter in model.parameters() if parameter.requires_grad], **arguments,
    )
    options["optimizer"] = instance
    return options, {"name": name, **instance.defaults}
