# builtin

# external
import pytest
import torch

# internal
from src.game.models import build_model, construction
from src.game.train import GameTrainer, GameSelfPlayTrainer
from src.game.train.imitation import pretrain
from src.game.train import imitation_data as data_module


def test_backbones_share_cached_data_and_initialize_with_fresh_optimizers(tmp_path, monkeypatch):
    monkeypatch.setattr(construction, "load_backbone_config", lambda family: (
        {"channels": 4, "blocks": 1} if family == "resnet" else {"hidden_dims": [8], "activation": "tanh"}
    ))
    cache = tmp_path / "dataset.pt"
    artifacts = []
    for family in ("feedforward", "resnet"):
        torch.manual_seed(543)
        initial = build_model("ppo", family)
        before = {name: tensor.clone() for name, tensor in initial.state_dict().items()}
        output = tmp_path / f"{family}.pt"
        pretrain(output, "ppo", model=family, dataset_path=cache, games=2, validation_games=1, epochs=1)
        saved = torch.load(output, weights_only=True)
        artifacts.append(saved)
        for role in ("policy", "value"):
            assert any(not torch.equal(tensor, before[name]) for name, tensor in saved["model"].items()
                       if name.startswith(f"models.{role}."))
        for algorithm, trainer_type in (("ppo", GameTrainer), ("alphazero", GameSelfPlayTrainer)):
            run = trainer_type(str(tmp_path / f"{family}_{algorithm}"), algorithm, model=family,
                               initial_model=str(output), plot_metrics=False)
            assert not run.learner.optimizer.state
            for name, tensor in run.learner.model.state_dict().items():
                torch.testing.assert_close(tensor, saved["model"][name], rtol=0, atol=0)
        monkeypatch.setattr(data_module, "tactical_examples", lambda *args, **kwargs: pytest.fail("cached data regenerated"))
    assert artifacts[0]["dataset"] == artifacts[1]["dataset"]
    cached = torch.load(cache, weights_only=True)
    assert artifacts[0]["dataset"]["identity"] == cached["identity"]
    assert cached["generation"]["seed"] != cached["generation"]["validation_seed"]
    assert artifacts[0]["pretraining"]["epochs"] == 1


def test_cached_settings_and_integrity_are_validated(tmp_path):
    path = tmp_path / "dataset.pt"
    options = dict(games=1, validation_games=1, max_noise=0.5, random_opening_stones=0, seed=1)
    data = data_module.imitation_data(path, **options)
    with pytest.raises(ValueError, match="settings"):
        data_module.imitation_data(path, **(options | {"seed": 2}))
    data["train"][2][0] *= -1
    data["identity"] = "corrupted"
    torch.save(data, path)
    with pytest.raises(ValueError, match="identity"):
        data_module.imitation_data(path, **options)


@pytest.mark.parametrize("algorithm", ["dqn", "klent", "sarsa", "sarsa_lambda", "td_lambda"])
def test_unsupported_roles_rejected_before_generating_data(tmp_path, monkeypatch, algorithm):
    monkeypatch.setattr(data_module, "tactical_examples", lambda *args, **kwargs: pytest.fail("generated data"))
    with pytest.raises(ValueError, match="policy and value"):
        pretrain(tmp_path / "model.pt", algorithm, model="resnet")
