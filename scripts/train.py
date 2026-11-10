import argparse
from pathlib import Path

import yaml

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
    
    if config.get("mode") not in ("policy", "action_value"):
        raise ValueError("mode must be 'policy' or 'action_value'")
    
    for key in ("policy_kwargs", "optimization_kwargs", "value_function_kwargs", "q_function_kwargs"):
        if key in config and (
            not isinstance(config[key], dict)
            or not all(isinstance(name, str) for name in config[key])
        ):
            raise ValueError(f"{key} must be a mapping with string keys")
        
    if "weights_path" in config:
        raise ValueError("weights_path is determined by save_path; omit it from the config")
    
    return config, num_episodes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Connect6 from a YAML config")
    parser.add_argument("config", type=Path, help="Path to the training YAML file")
    args = parser.parse_args(argv)
    
    try:
        trainer_kwargs, num_episodes = load_config(args.config)
        trainer = GameTrainer(**trainer_kwargs)
    except (OSError, yaml.YAMLError, TypeError, ValueError) as error:
        parser.error(str(error))
        
    trainer.train_multiple(num_episodes)

if __name__ == "__main__":
    main()
