# builtin
import argparse
from pathlib import Path
from time import perf_counter

# external
import yaml

# internal
from src.game.train import GameSelfPlayTrainer, GameTrainer
from src.rl.train.checkpoint import validate_milestones


def load_config(path: str | Path) -> tuple[dict, int]:
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not all(isinstance(key, str) for key in config):
        raise ValueError("Config must be a YAML mapping with string keys")
    if "num_rounds" in config:
        raise ValueError("num_rounds is retired; use num_episodes for a cumulative completed-game budget")
    count_key = "num_episodes"
    count = config.pop(count_key, None)
    if type(count) is not int or count < 1:
        raise ValueError(f"{count_key} must be a positive integer")
    if not isinstance(config.get("save_path"), str) or not config["save_path"].strip():
        raise ValueError("save_path must be a nonempty string")
    if config.get("algorithm") not in ("actor_critic", "sarsa", "td_lambda", "sarsa_lambda", "dqn", "ppo", "klent", "alphazero"):
        raise ValueError("algorithm must be 'actor_critic', 'sarsa', 'td_lambda', 'sarsa_lambda', 'dqn', 'ppo', 'klent', or 'alphazero'")
    if "model" in config and config["model"] not in ("resnet", "feedforward"):
        raise ValueError("model must be 'resnet' or 'feedforward'")
    allowed = {
        "save_path", "algorithm", "model", "device", "seed", "optimizer", "learner_kwargs", "strategy_kwargs",
        "epsilon_min", "epsilon_decay", "resume", "checkpoint_interval", "checkpoint_episodes", "plot_metrics",
        "model_kwargs", "environment_kwargs", "opponent", "opponent_kwargs", "shaping_kwargs", "initial_model",
    }
    if config["algorithm"] == "alphazero":
        allowed = {
            "save_path", "algorithm", "model", "device", "seed", "optimizer", "learner_kwargs", "search_kwargs",
            "replay_kwargs", "reference_player", "games_per_round", "updates_per_round",
            "batch_size", "resume", "checkpoint_interval", "checkpoint_episodes", "plot_metrics", "model_kwargs", "opponent", "opponent_kwargs", "initial_model",
        }
    if unknown := config.keys() - allowed:
        raise ValueError(f"Unknown training options: {sorted(unknown)}")
    for key in ("optimizer", "learner_kwargs", "strategy_kwargs", "search_kwargs", "replay_kwargs", "model_kwargs", "environment_kwargs", "opponent_kwargs", "shaping_kwargs",
    ):
        if key in config and (
            not isinstance(config[key], dict)
            or not all(isinstance(name, str) for name in config[key])
        ):
            raise ValueError(f"{key} must be a mapping with string keys")
    for key in ("resume", "plot_metrics"):
        if key in config and type(config[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if "checkpoint_episodes" in config:
        validate_milestones(config["checkpoint_episodes"], total=count)
    return config, count


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Connect6 from a YAML config")
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    try:
        trainer_kwargs, count = load_config(args.config)
        trainer_type = GameSelfPlayTrainer if trainer_kwargs["algorithm"] == "alphazero" else GameTrainer
        trainer = trainer_type(**trainer_kwargs)
        started = perf_counter()
        trainer.train_until(count)
        print(f"games={trainer.completed_episodes} moves={trainer.environment_steps} "
              f"updates={trainer.learner_updates} elapsed_seconds={perf_counter() - started:.2f}")
    except (OSError, yaml.YAMLError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
