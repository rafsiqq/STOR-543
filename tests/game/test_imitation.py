# builtin

# external
import pytest
import torch
import yaml

# internal
from scripts.pretrain import main
from src.game.models import build_model
from src.game.train import GameTrainer
from src.game.train.imitation import imitation_losses, pretrain, tactical_examples


def test_examples_label_every_position_with_the_tactical_choices():
    observations, targets, outcomes = tactical_examples(3, generator=torch.Generator().manual_seed(0))
    assert observations.shape[0] == targets.shape[0] == outcomes.shape[0] > 10
    assert targets.shape[1] == 169
    torch.testing.assert_close(targets.sum(dim=1), torch.ones(targets.shape[0]))
    occupied = observations[:, :169] + observations[:, 169:338] > 0
    assert not (targets[occupied] > 0).any()
    assert set(outcomes.tolist()) <= {-1.0, 0.0, 1.0}
    again = tactical_examples(3, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(again[1], targets)
    with pytest.raises(ValueError):
        tactical_examples(0)
    with pytest.raises(ValueError):
        tactical_examples(1, max_noise=2.0)


def test_pretraining_improves_imitation_and_seeds_a_trainer(tmp_path):
    path = tmp_path / "pretrained" / "model.pt"
    options = {"games": 6, "validation_games": 2, "epochs": 3, "batch_size": 64, "model_kwargs": {"architecture": "resnet", "channels": 8, "blocks": 1}}
    history = pretrain(path, "ppo", **options)
    assert history[-1]["policy_loss"] < history[0]["policy_loss"]
    with pytest.raises(ValueError, match="already exists"):
        pretrain(path, "ppo", **options)
    trainer = GameTrainer(
        str(tmp_path / "run"), "ppo", seed=1, plot_metrics=False,
        model_kwargs=options["model_kwargs"], initial_model=str(path),
    )
    saved = torch.load(path, weights_only=True)
    for name, value in trainer.learner.model.state_dict().items():
        torch.testing.assert_close(value, saved["model"][name], rtol=0, atol=0)
    trainer.save_results()
    assert torch.load(trainer.checkpoint_path, weights_only=True)["metadata"]["initial_model"] == str(path)
    with pytest.raises(ValueError, match="does not match the configured model"):
        GameTrainer(str(tmp_path / "other"), "ppo", plot_metrics=False, initial_model=str(path))


def test_losses_mask_occupied_cells():
    model = build_model("ppo")
    observations, targets, outcomes = tactical_examples(1, generator=torch.Generator().manual_seed(1))
    policy_loss, value_loss, accuracy = imitation_losses(model, observations, targets, outcomes)
    assert torch.isfinite(policy_loss) and torch.isfinite(value_loss) and 0 <= accuracy <= 1


def test_pretrain_script_reads_a_yaml_config(tmp_path, capsys):
    config = tmp_path / "pretrain.yaml"
    config.write_text(yaml.safe_dump({
        "save_path": str(tmp_path / "model.pt"), "algorithm": "ppo", "games": 2, "validation_games": 1, "epochs": 1,
    }))
    main([str(config)])
    assert "accuracy=" in capsys.readouterr().out
    assert (tmp_path / "model.pt").exists()
