# builtin
from pathlib import Path
import re

# external
import pytest

# internal
from scripts.train import load_config
from src.game.train import GameTrainer, GameSelfPlayTrainer


CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "train"
CANONICAL = ["one_step_actor_critic", "one_step_td_action_value", "sarsa_lambda", "td_lambda",
             "dqn", "dqn_ddqn", "ppo", "klent", "alphazero"]


def test_only_canonical_configs_remain_and_documented_paths_exist():
    assert {path.stem for path in CONFIGS.glob("*.yaml")} == set(CANONICAL)
    root = CONFIGS.parents[1]
    assert [path.name for path in (root / "configs/pretrain").glob("*.yaml")] == ["tactical_imitation.yaml"]
    text = (root / "README.md").read_text(encoding="utf-8")
    for path in re.findall(r"configs/(?:train|pretrain)/[\w]+\.yaml", text):
        assert (root / path).is_file(), path


@pytest.mark.parametrize("name", CANONICAL)
@pytest.mark.parametrize("family", ["feedforward", "resnet"])
@pytest.mark.parametrize("opponent", ["self_play", "tactical"])
def test_canonical_configs_smoke_both_backbones_and_opponents(tmp_path, short_games, name, family, opponent):
    options, episodes = load_config(CONFIGS / f"{name}.yaml")
    assert episodes == 3000
    assert options["checkpoint_episodes"] == [1000, 2000, 3000]
    assert "initial_model" not in options
    options.update(save_path=str(tmp_path), model=family, opponent=opponent,
                   checkpoint_episodes=[1], plot_metrics=False)
    algorithm = options["algorithm"]
    if algorithm == "alphazero":
        options.update(search_kwargs={"max_simulations": 1}, batch_size=2,
                       replay_kwargs={"capacity": 512, "min_size": 2}, updates_per_round=1)
        run = GameSelfPlayTrainer(**options)
    else:
        run = GameTrainer(**options)
    run.train_until(1)
    assert run.completed_episodes == 1
    assert run.learner.model.spec["family"] == family
    assert (tmp_path / "checkpoints/episode_1.pt").is_file()


def test_double_dqn_config_matches_dqn_except_algorithm_options_and_output():
    standard, budget = load_config(CONFIGS / "dqn.yaml")
    double, double_budget = load_config(CONFIGS / "dqn_ddqn.yaml")
    assert budget == double_budget
    assert standard.pop("save_path") != double.pop("save_path")
    assert double["learner_kwargs"].pop("double_q") is True
    assert double["learner_kwargs"].pop("target_clip") == 1.0
    assert standard == double
