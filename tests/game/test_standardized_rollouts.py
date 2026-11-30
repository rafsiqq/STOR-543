# builtin
from pathlib import Path

# external
import pytest
import torch

# internal
from scripts.train import load_config
from src.game.agent import GameAgent
from src.game.elements import GameAction
from src.game.train import GameTrainer
from src.game.train.imitation import pretrain
from src.rl.experience import Decision


MOVES = [(0, 0), (2, 0), (2, 1), (0, 1), (0, 2), (2, 2),
         (4, 0), (0, 3), (0, 4), (4, 1), (4, 2), (0, 5)]


@pytest.mark.parametrize("family", ["resnet", "feedforward"])
@pytest.mark.parametrize("algorithm", ["ppo", "klent"])
def test_independent_rollout_models_resume_exactly(tmp_path, monkeypatch, family, algorithm):
    monkeypatch.setattr(GameAgent, "act", lambda self, state, **kwargs: Decision(
        GameAction(state.get_player_index(), MOVES[int((state.board != 0).sum())])))
    options = {"model": family, "plot_metrics": False, "seed": 7, "learner_kwargs": (
        {"rollout_episodes": 2, "epochs": 1, "batch_size": 6} if algorithm == "ppo"
        else {"buffer_size": 20, "batch_size": 6}
    )}
    run = GameTrainer(str(tmp_path), algorithm, **options)
    role = "value" if algorithm == "ppo" else "action_value"
    policy = list(run.learner.model.models["policy"].parameters())
    other = list(run.learner.model.models[role].parameters())
    assert not {p.data_ptr() for p in policy} & {p.data_ptr() for p in other}
    before = {name: value.clone() for name, value in run.learner.model.state_dict().items()}
    run.run_train_episode()
    assert run.learner_updates == 0
    run.save_results()
    run.run_train_episode()
    assert run.learner_updates == (4 if algorithm == "ppo" else 1)
    for name in ("policy", role):
        assert any(not torch.equal(value, before[f"models.{name}.{key}"])
                   for key, value in run.learner.model.models[name].state_dict().items())
    resumed = GameTrainer(str(tmp_path), algorithm, **(options | {"seed": 99, "resume": True}))
    resumed.run_train_episode()
    assert resumed.learner_updates == run.learner_updates
    assert resumed.logger.state_dict() == run.logger.state_dict()
    for name, value in run.learner.model.state_dict().items():
        torch.testing.assert_close(resumed.learner.model.state_dict()[name], value, rtol=0, atol=0)


@pytest.mark.parametrize("family", ["resnet", "feedforward"])
def test_standardized_pretraining_seeds_fine_tuning(tmp_path, family):
    path = tmp_path / "pretrained.pt"
    pretrain(path, "ppo", model=family, games=2, validation_games=1, epochs=1)
    run = GameTrainer(str(tmp_path / "run"), "ppo", model=family, initial_model=str(path), plot_metrics=False)
    saved = torch.load(path, weights_only=True)
    assert saved["model_spec"] == run.learner.model.spec
    for name, value in saved["model"].items():
        torch.testing.assert_close(run.learner.model.state_dict()[name], value, rtol=0, atol=0)


@pytest.mark.parametrize("family", ["resnet", "feedforward"])
@pytest.mark.parametrize("algorithm", ["ppo", "klent"])
def test_standardized_rollout_example_configs(tmp_path, family, algorithm):
    path = Path(__file__).resolve().parents[2] / "configs" / "train" / f"{algorithm}.yaml"
    options, episodes = load_config(path)
    run = GameTrainer(**(options | {"save_path": str(tmp_path), "plot_metrics": False, "model": family}))
    assert episodes > 0
    assert run.learner.model.spec["family"] == family
    with pytest.raises(ValueError, match="model_kwargs"):
        GameTrainer(str(tmp_path / "invalid"), algorithm, model=family, model_kwargs={"architecture": "resnet"})
