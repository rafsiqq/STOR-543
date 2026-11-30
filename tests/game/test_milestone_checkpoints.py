# builtin

# external
import pytest
import torch

# internal
from src.game.models import construction
from src.game.train import GameTrainer, GameSelfPlayTrainer
from src.rl.train.checkpoint import validate_milestones


@pytest.mark.parametrize("episodes", [[0], [True], [2, 1], [1, 1], "1000", [1.5], None])
def test_invalid_milestones(episodes):
    with pytest.raises(ValueError, match="checkpoint_episodes"):
        validate_milestones(episodes)
    with pytest.raises(ValueError, match="exceed"):
        validate_milestones([4], total=3)


@pytest.mark.parametrize("algorithm", ["dqn", "double_dqn", "alphazero"])
@pytest.mark.parametrize("opponent", ["self_play", "tactical"])
@pytest.mark.parametrize("family", ["feedforward", "resnet"])
def test_exact_snapshots_and_interrupted_resume(tmp_path, monkeypatch, short_games, algorithm, opponent, family):
    monkeypatch.setattr(construction, "load_backbone_config", lambda family: (
        {"channels": 4, "blocks": 1} if family == "resnet" else {"hidden_dims": [8], "activation": "tanh"}
    ))
    options = dict(model=family, opponent=opponent, seed=7, plot_metrics=False,
                   checkpoint_episodes=[2, 4, 6], checkpoint_interval=100)
    if opponent == "tactical":
        options["opponent_kwargs"] = dict(mistake_rate=0.8, mistake_rate_final=0.0, mistake_rate_episodes=4)
    trainer_type = GameSelfPlayTrainer if algorithm == "alphazero" else GameTrainer
    if algorithm == "alphazero":
        options.update(games_per_round=3, batch_size=2, search_kwargs={"max_simulations": 1})
    else:
        options["learner_kwargs"] = dict(batch_size=2, buffer_capacity=512, warmup_transitions=2, update_every=4)
    if algorithm == "double_dqn":
        options["learner_kwargs"].update(double_q=True, target_clip=1.0)
        algorithm = "dqn"
    continuous = trainer_type(str(tmp_path / "continuous"), algorithm, **options)
    continuous.train_until(6)
    split = trainer_type(str(tmp_path / "split"), algorithm, **options)
    save = split.save_results

    def interrupt_at_first_milestone(**kwargs):
        save(**kwargs)
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(split, "save_results", interrupt_at_first_milestone)
    with pytest.raises(RuntimeError, match="simulated"):
        split.train_until(6)
    assert split.completed_episodes == 2
    first = (split.save_path / "checkpoints/episode_2.pt").read_bytes()
    resumed = trainer_type(str(tmp_path / "split"), algorithm, **options, resume=True)
    if opponent == "tactical":
        assert resumed.collector.agent.opponent.mistake_rate == pytest.approx(0.4)
    resumed.train_until(6)
    assert resumed.completed_episodes == 6
    if opponent == "tactical":
        assert resumed.collector.agent.opponent.mistake_rate == 0.0
        assert continuous.collector.agent.opponent.mistake_rate == 0.0
    assert (split.save_path / "checkpoints/episode_2.pt").read_bytes() == first
    assert resumed.logger.state_dict() == continuous.logger.state_dict()
    for name, value in continuous.learner.model.state_dict().items():
        torch.testing.assert_close(resumed.learner.model.state_dict()[name], value, rtol=0, atol=0)
    for episode in (2, 4, 6):
        snapshot = torch.load(resumed.save_path / f"checkpoints/episode_{episode}.pt", weights_only=True)
        counters = snapshot["counters"] if algorithm == "alphazero" else snapshot
        assert counters["completed_episodes"] == episode
        expected = torch.load(continuous.save_path / f"checkpoints/episode_{episode}.pt", weights_only=True)
        for name, value in expected["learner"]["model"].items():
            torch.testing.assert_close(snapshot["learner"]["model"][name], value, rtol=0, atol=0)
    latest = torch.load(resumed.checkpoint_path, weights_only=True)
    assert latest["learner"].keys() == snapshot["learner"].keys()
    assert sorted(path.name for path in (resumed.save_path / "checkpoints").iterdir()) == [
        "episode_2.pt", "episode_4.pt", "episode_6.pt",
    ]


def test_final_milestone_saved_once(tmp_path, monkeypatch):
    run = GameTrainer(str(tmp_path), "sarsa", model="feedforward", opponent="tactical", seed=2,
                      checkpoint_interval=1, checkpoint_episodes=[1], plot_metrics=False)
    saves = []
    original = torch.save

    def counted(*args, **kwargs):
        saves.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "save", counted)
    run.train_until(1)
    assert len(saves) == 1
