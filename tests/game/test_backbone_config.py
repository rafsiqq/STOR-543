# builtin

# external
import pytest

# internal
from src.game.models.config import load_backbone_config
from src.game.models.specification import validate_backbone


def test_central_configs_load_outside_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_backbone_config("cnn")["channels"] == [32, 32, 32, 32]
    assert load_backbone_config("feedforward")["hidden_dims"] == [256, 128]
    first = load_backbone_config("cnn")
    first["channels"].append(999)
    assert load_backbone_config("cnn")["channels"] == [32, 32, 32, 32]


@pytest.mark.parametrize("family", ["linear", "../cnn", None, {}])
def test_unknown_family_rejected(family):
    with pytest.raises(ValueError, match="model"):
        load_backbone_config(family)


@pytest.mark.parametrize("family,settings", [
    ("cnn", {"channels": [], "activation": "relu", "kernel_size": 3}),
    ("cnn", {"channels": [True], "activation": "relu", "kernel_size": 3}),
    ("cnn", {"channels": [4], "activation": "relu", "kernel_size": 2}),
    ("cnn", {"channels": [4], "activation": "relu", "kernel_size": True}),
    ("feedforward", {"hidden_dims": [0], "activation": "relu"}),
    ("feedforward", {"hidden_dims": [4], "activation": "unknown"}),
    ("feedforward", {"hidden_dims": [4], "activation": "relu", "extra": 1}),
    ("feedforward", {}),
    ("feedforward", None),
])
def test_invalid_backbone_settings_rejected(family, settings):
    with pytest.raises(ValueError):
        validate_backbone(family, settings)
