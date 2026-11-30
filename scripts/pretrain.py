# builtin
import argparse
from pathlib import Path

# external
import yaml

# internal
from src.game.train.imitation import pretrain


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pretrain a Connect6 model to imitate the tactical player")
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    try:
        config = yaml.safe_load(args.config.read_text())
        if not isinstance(config, dict):
            raise ValueError("Pretraining config must be a mapping")
        for entry in pretrain(**config):
            print(
                f"epoch={entry['epoch']} examples={entry['examples']} policy_loss={entry['policy_loss']:.3f} "
                f"value_loss={entry['value_loss']:.3f} accuracy={entry['accuracy']:.3f}", flush=True,
            )
    except (OSError, yaml.YAMLError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
