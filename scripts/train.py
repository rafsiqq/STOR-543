# builtin
import argparse
from pathlib import Path

# external
import yaml

# internal
from src.game.train import GameTrainer


def load_config(path: str | Path) -> tuple[dict, int]:
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not all(isinstance(key, str) for key in config):
        raise ValueError("Config must be a YAML mapping with string keys")
    num_episodes = config.pop("num_episodes", None)
    if type(num_episodes) is not int or num_episodes < 1:
        raise ValueError("num_episodes must be a positive integer")
    if not isinstance(config.get("save_path"), str) or not config["save_path"].strip():
        raise ValueError("save_path must be a nonempty string")
    if config.get("algorithm") not in ("actor_critic", "sarsa", "td_lambda", "sarsa_lambda", "dqn", "ppo"):
        raise ValueError(
            "algorithm must be 'actor_critic', 'sarsa', 'td_lambda', 'sarsa_lambda', 'dqn', or 'ppo'"
        )
    allowed = {
        "save_path", "algorithm", "device", "seed", "learner_kwargs", "strategy_kwargs",
        "epsilon_min", "epsilon_decay", "resume", "checkpoint_interval", "plot_metrics",
    }
    if unknown := config.keys() - allowed:
        raise ValueError(f"Unknown training options: {sorted(unknown)}")
    for key in ("learner_kwargs", "strategy_kwargs"):
        if key in config and (
            not isinstance(config[key], dict)
            or not all(isinstance(name, str) for name in config[key])
        ):
            raise ValueError(f"{key} must be a mapping with string keys")
    for key in ("resume", "plot_metrics"):
        if key in config and type(config[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    return config, num_episodes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Connect6 from a YAML config")
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    try:
        trainer_kwargs, num_episodes = load_config(args.config)
        trainer = GameTrainer(**trainer_kwargs)
        trainer.train_multiple(num_episodes)
    except (OSError, yaml.YAMLError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
