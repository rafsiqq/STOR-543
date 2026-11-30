# builtin
from pathlib import Path

# external
import pytest
import torch
import yaml

# internal
from scripts.train import load_config, main
from src.game.agent import GameAgent
from src.game.elements import GameAction
from src.game.train import GameTrainer
from src.rl.experience import Decision
from src.rl.learn import DQN, OneStepActorCritic, OneStepSARSA, ProximalPolicyOptimization, SARSALambda


@pytest.mark.parametrize("filename,learner", [
    ("one_step_actor_critic.yaml", OneStepActorCritic),
    ("one_step_td_action_value.yaml", OneStepSARSA),
    ("sarsa_lambda.yaml", SARSALambda),
    ("dqn.yaml", DQN),
    ("dqn_ddqn.yaml", DQN),
    ("ppo.yaml", ProximalPolicyOptimization),
])
def test_example_configs_construct_expected_components(tmp_path, filename, learner):
    config_path = Path(__file__).resolve().parents[2] / "configs" / "train" / filename
    kwargs, episodes = load_config(config_path)
    kwargs["save_path"] = str(tmp_path / "run")
    trainer = GameTrainer(**kwargs)
    assert episodes > 0
    assert isinstance(trainer.learner, learner)
    assert trainer.collector.agent.model is trainer.learner.model


def test_double_dqn_config_enables_double_q_and_target_clipping():
    config_path = Path(__file__).resolve().parents[2] / "configs" / "train" / "dqn_ddqn.yaml"
    kwargs, episodes = load_config(config_path)
    assert episodes == 3000
    assert kwargs["model"] == "resnet"
    assert kwargs["opponent"] == "self_play"
    assert kwargs["checkpoint_episodes"] == [1000, 2000, 3000]
    assert kwargs["optimizer"]["name"] == "adam"
    assert "learning_rate" not in kwargs["learner_kwargs"]
    assert kwargs["learner_kwargs"]["double_q"] is True
    assert kwargs["learner_kwargs"]["target_clip"] == 1.0


@pytest.mark.parametrize("config", [
    "", "[]", "42", "1: value",
    "save_path: runs/test\nalgorithm: sarsa",
    "save_path: runs/test\nalgorithm: sarsa\nnum_episodes: true",
    "save_path: runs/test\nalgorithm: sarsa\nnum_episodes: 0",
    "save_path: runs/test\nalgorithm: sarsa\nnum_episodes: 1.5",
    "save_path: runs/test\nalgorithm: typo\nnum_episodes: 1",
    "save_path: 123\nalgorithm: sarsa\nnum_episodes: 1",
    "save_path: runs/test\nalgorithm: sarsa\nnum_episodes: 1\nlearner_kwargs: []",
    "save_path: runs/test\nalgorithm: sarsa\nnum_episodes: 1\nstrategy_kwargs: {1: 2}",
    "save_path: runs/test\nalgorithm: sarsa\nnum_episodes: 1\nresume: 1",
    "save_path: runs/test\nalgorithm: sarsa\nnum_episodes: 1\nmode: action_value",
])
def test_invalid_config_rejected(tmp_path, config):
    path = tmp_path / "invalid.yaml"
    if "algorithm: sarsa" in config:
        config += "\nmodel: feedforward\n"
    path.write_text(config)
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize("content", ["[unterminated", "!!python/object:builtins.object {}"])
def test_malformed_and_object_yaml_rejected(tmp_path, content):
    path = tmp_path / "invalid.yaml"
    path.write_text(content)
    with pytest.raises(yaml.YAMLError):
        load_config(path)


def test_cli_reports_missing_file(capsys, tmp_path):
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path / "missing.yaml")])
    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize("options", [{"learner_kwargs": {"typo": 1}}, {"strategy_kwargs": {"typo": 1}}])
def test_unknown_constructor_options_rejected(tmp_path, options):
    with pytest.raises(TypeError):
        GameTrainer(str(tmp_path), "sarsa", model="feedforward", **options)


def test_dqn_sampler_seed_is_independent_and_conflicts_are_rejected(tmp_path):
    trainer = GameTrainer(str(tmp_path / "seeded"), "dqn", model="feedforward", seed=4, plot_metrics=False)
    expected = torch.Generator(device="cpu").manual_seed(5)
    assert torch.equal(trainer.learner.sampler.get_state(), expected.get_state())
    with pytest.raises(TypeError, match="seed"):
        GameTrainer(
            str(tmp_path / "duplicate-seed"),
            "dqn", model="feedforward",
            seed=4,
            learner_kwargs={"seed": 9},
        )


@pytest.mark.parametrize("algorithm", ["actor_critic", "sarsa", "td_lambda", "sarsa_lambda"])
def test_yaml_cli_trains_and_saves_one_episode(tmp_path, monkeypatch, algorithm):
    moves = [(0, 0), (2, 0), (2, 1), (0, 1), (0, 2), (2, 2),
             (4, 0), (0, 3), (0, 4), (4, 1), (4, 2), (0, 5)]
    monkeypatch.setattr(GameAgent, "act", lambda self, state, **kwargs: Decision(
        GameAction(state.get_player_index(), moves[int((state.board != 0).sum())])))
    output = tmp_path / "run"
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump({
        "save_path": str(output), "algorithm": algorithm, "model": "feedforward", "num_episodes": 1, "plot_metrics": False,
        "learner_kwargs": {"discount": 0.85},
    }))
    main([str(path)])
    checkpoint = torch.load(output / "checkpoint.pt", weights_only=True)
    assert checkpoint["completed_episodes"] == 1
    assert checkpoint["learner_updates"] == 12
    assert (output / "logs" / "episode_length.csv").is_file()
    with pytest.raises(ValueError, match="enable resume"):
        GameTrainer(str(output), algorithm, model="feedforward")


def test_legacy_numpy_run_is_not_silently_reused(tmp_path):
    (tmp_path / "parameters").mkdir()
    with pytest.raises(ValueError, match="Legacy NumPy"):
        GameTrainer(str(tmp_path), "sarsa", model="feedforward")


@pytest.mark.parametrize("family", ["cnn", "feedforward", "resnet"])
@pytest.mark.parametrize("algorithm", ["actor_critic", "sarsa", "td_lambda", "sarsa_lambda", "dqn"])
def test_every_standard_method_accepts_both_families(tmp_path, family, algorithm):
    trainer = GameTrainer(str(tmp_path), algorithm, model=family, plot_metrics=False)
    assert trainer.learner.model.spec["family"] == family
    assert trainer._checkpoint_metadata()["model_spec"] == trainer.learner.model.spec


@pytest.mark.parametrize("family", ["linear", {"type": "cnn"}])
def test_invalid_model_selectors_are_rejected(tmp_path, family):
    path = tmp_path / "invalid.yaml"
    config = {"save_path": str(tmp_path / "run"), "algorithm": "sarsa", "num_episodes": 1}
    config["model"] = family
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="model"):
        load_config(path)


def test_omitting_model_preserves_main_config_and_checkpoint_format(tmp_path):
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump({
        "save_path": str(tmp_path / "run"), "algorithm": "sarsa", "num_episodes": 1,
        "plot_metrics": False,
    }))
    options, episodes = load_config(path)
    run = GameTrainer(**options)
    assert episodes == 1
    assert run.learner.model.spec["architecture"] == "linear"
    assert "version" not in run.learner.model.spec
