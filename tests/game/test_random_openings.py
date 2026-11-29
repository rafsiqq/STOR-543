# builtin

# external
import pytest
import torch
import yaml

# internal
from scripts.train import main
from src.game.environment import GameEnvironment
from src.game.train import GameTrainer


def stones(state):
    return int((state.board != 0).sum())


def test_default_environment_starts_from_an_empty_board():
    assert stones(GameEnvironment().reset()) == 0


def test_openings_vary_stay_within_the_limit_and_follow_turn_order():
    environment = GameEnvironment(random_opening_stones=8, generator=torch.Generator().manual_seed(1))
    counts = set()
    for _ in range(200):
        state = environment.reset()
        count = stones(state)
        counts.add(count)
        assert not state.is_terminal()
        sequence = [1] + [2, 2, 1, 1] * 2
        assert int((state.board == 1).sum()) == sequence[:count].count(1)
        assert int((state.board == 2).sum()) == sequence[:count].count(2)
        assert state.get_player_index() == sequence[count]
    assert counts == set(range(9))


def test_openings_are_reproducible_from_the_generator():
    def boards(seed):
        environment = GameEnvironment(random_opening_stones=6, generator=torch.Generator().manual_seed(seed))
        return [environment.reset().board.copy() for _ in range(10)]
    assert all((a == b).all() for a, b in zip(boards(3), boards(3)))
    assert any((a != b).any() for a, b in zip(boards(3), boards(4)))


@pytest.mark.parametrize("value", [-1, 11, 2.0, True])
def test_invalid_opening_counts_rejected(value):
    with pytest.raises(ValueError):
        GameEnvironment(random_opening_stones=value)


@pytest.mark.parametrize("algorithm", ["actor_critic", "sarsa"])
def test_trainer_learns_only_from_model_decisions_after_the_opening(tmp_path, algorithm):
    trainer = GameTrainer(
        str(tmp_path / algorithm), algorithm, seed=5, plot_metrics=False,
        environment_kwargs={"random_opening_stones": 8},
    )
    openings = set()
    for _ in range(6):
        trainer.run_train_episode()
        first = trainer.collector.trajectory[0].state
        openings.add(stones(first))
        assert stones(trainer.collector.trajectory[-1].result.next_state) == stones(first) + len(trainer.collector.trajectory)
    assert len(openings) > 1


def test_checkpoint_resume_matches_uninterrupted_training_with_openings(tmp_path):
    output = str(tmp_path / "run")
    options = {"seed": 7, "plot_metrics": False, "environment_kwargs": {"random_opening_stones": 6}}
    control = GameTrainer(output, "actor_critic", **options)
    control.run_train_episode()
    control.save_results()
    control.run_train_episode()
    resumed = GameTrainer(output, "actor_critic", **{**options, "seed": 99, "resume": True})
    resumed.run_train_episode()
    assert resumed.environment_steps == control.environment_steps
    for name, value in control.learner.model.state_dict().items():
        torch.testing.assert_close(resumed.learner.model.state_dict()[name], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match="does not match"):
        GameTrainer(output, "actor_critic", seed=7, plot_metrics=False, resume=True)


def test_yaml_config_accepts_environment_options(tmp_path, capsys):
    path = tmp_path / "training.yaml"
    config = {
        "save_path": str(tmp_path / "run"), "algorithm": "sarsa", "num_episodes": 1,
        "plot_metrics": False, "environment_kwargs": {"random_opening_stones": 4},
    }
    path.write_text(yaml.safe_dump(config))
    main([str(path)])
    checkpoint = torch.load(tmp_path / "run" / "checkpoint.pt", weights_only=True)
    assert checkpoint["metadata"]["environment"] == {"random_opening_stones": 4}
    path.write_text(yaml.safe_dump(config | {"save_path": str(tmp_path / "bad"), "environment_kwargs": {"random_opening_stones": 99}}))
    with pytest.raises(SystemExit):
        main([str(path)])
    capsys.readouterr()
