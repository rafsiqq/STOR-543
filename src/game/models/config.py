# builtin
from pathlib import Path

# external
import yaml

# internal
from src.game.models.specification import validate_backbone


MODEL_CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "models"


def load_backbone_config(family: str) -> dict:
    if not isinstance(family, str) or family not in ("cnn", "feedforward", "resnet"):
        raise ValueError("model must be 'cnn' or 'feedforward'")
    with (MODEL_CONFIG_DIR / f"{family}.yaml").open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    return validate_backbone(family, settings)
