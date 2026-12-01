# builtin

# external
import pytest
import torch

# internal
from src.game.constants import MODEL_IN_DIM
from src.game.models import build_from_spec
from src.game.train import GameSelfPlayTrainer, GameTrainer


@pytest.mark.parametrize("family", ["cnn", "feedforward", "resnet"])
@pytest.mark.parametrize("algorithm", ["actor_critic", "dqn", "alphazero", "ppo", "klent"])
def test_model_checkpoint_predictions_and_resume(tmp_path, family, algorithm, monkeypatch):
    trainer_type = GameSelfPlayTrainer if algorithm == "alphazero" else GameTrainer
    run = trainer_type(str(tmp_path), algorithm, model=family, seed=3, plot_metrics=False)
    observations = torch.randn(2, MODEL_IN_DIM)
    expected = run.learner.model(observations)
    run.save_results()
    checkpoint = torch.load(run.checkpoint_path, weights_only=True)
    spec = checkpoint["metadata"]["model_spec"]
    restored = trainer_type(str(tmp_path), algorithm, model=family, resume=True, plot_metrics=False)
    assert restored.learner.model.spec == spec
    monkeypatch.setattr("src.game.models.construction.load_backbone_config", lambda family: pytest.fail("read YAML"))
    inference = build_from_spec(spec, algorithm=algorithm)
    inference.load_state_dict(checkpoint["learner"]["model"])
    for field in ("policy_logits", "values", "action_values"):
        if getattr(expected, field) is not None:
            torch.testing.assert_close(getattr(inference(observations), field), getattr(expected, field), rtol=0, atol=0)
            torch.testing.assert_close(getattr(restored.learner.model(observations), field), getattr(expected, field), rtol=0, atol=0)


@pytest.mark.parametrize("algorithm", ["sarsa", "alphazero"])
def test_legacy_and_different_architectures_rejected_before_restoring_weights(tmp_path, algorithm):
    trainer_type = GameSelfPlayTrainer if algorithm == "alphazero" else GameTrainer
    run = trainer_type(str(tmp_path), algorithm, model="feedforward", plot_metrics=False)
    run.save_results()
    with pytest.raises(ValueError, match="configuration"):
        trainer_type(str(tmp_path), algorithm, model="cnn", resume=True, plot_metrics=False)
    checkpoint = torch.load(run.checkpoint_path, weights_only=True)
    checkpoint["metadata"]["model_spec"] = {"architecture": "linear"}
    checkpoint["learner"]["model"] = {}
    torch.save(checkpoint, run.checkpoint_path)
    with pytest.raises(ValueError, match="legacy model specification"):
        trainer_type(str(tmp_path), algorithm, model="feedforward", resume=True, plot_metrics=False)
