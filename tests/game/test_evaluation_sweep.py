# builtin
import json

# external
import pytest

# internal
from scripts import evaluate_sweep as sweep
from scripts.evaluate import load_evaluation_agent
from scripts.evaluate_sweep import BACKBONES, MODELS, STAGES, TRAINING_OPPONENTS, checkpoint_grid, evaluate_sweep
from src.game.train import GameSelfPlayTrainer, GameTrainer
from src.rl.agent.search_agent import SearchAgent


def test_grid_covers_all_sixty_milestones_and_rejects_missing_files(tmp_path):
    for model in MODELS:
        for backbone in BACKBONES:
            for opponent in TRAINING_OPPONENTS:
                directory = tmp_path / model / backbone / opponent / "checkpoints"
                directory.mkdir(parents=True)
                for stage in STAGES:
                    (directory / f"episode_{stage}.pt").touch()
    grid = checkpoint_grid(tmp_path, MODELS, BACKBONES, TRAINING_OPPONENTS, STAGES)
    assert len(grid) == len(set(row[-1] for row in grid)) == 60
    grid[-1][-1].unlink()
    with pytest.raises(ValueError, match="Missing milestone checkpoints"):
        checkpoint_grid(tmp_path, MODELS, BACKBONES, TRAINING_OPPONENTS, STAGES)


@pytest.mark.parametrize("model", ["double_dqn", "alphazero"])
def test_sweep_runs_all_strengths_and_serializes_results(tmp_path, monkeypatch, short_games, model):
    directory = tmp_path / model / "feedforward" / "self_play"
    options = dict(model="feedforward", opponent="self_play", checkpoint_episodes=[1], plot_metrics=False)
    if model == "alphazero":
        trainer = GameSelfPlayTrainer(str(directory), "alphazero", search_kwargs={"max_simulations": 1}, **options)
    else:
        trainer = GameTrainer(str(directory), "dqn", learner_kwargs={"double_q": True}, **options)
    trainer.train_until(1)
    agent, _ = load_evaluation_agent(directory / "checkpoints/episode_1.pt")
    assert isinstance(agent, SearchAgent) == (model == "alphazero")
    output = tmp_path / "results.json"
    play_games = sweep.play_games
    calls = []

    def record_games(agent, **kwargs):
        calls.append(kwargs)
        return play_games(agent, **kwargs)

    monkeypatch.setattr(sweep, "play_games", record_games)
    report = evaluate_sweep(tmp_path, output, games=2, models=[model], backbones=["feedforward"],
                            training_opponents=["self_play"], stages=[1])
    assert json.loads(output.read_text()) == report
    assert report["complete"] is True
    assert report["expected_matchups"] == len(report["results"]) == 6
    assert [call["opponent"] for call in calls] == ["random"] + ["tactical"] * 5
    assert [call["mistake_rate"] for call in calls] == [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]
    for row in report["results"]:
        assert row["model"] == model
        assert row["wins"] == row["losses"] == 1
        assert row["draws"] == 0
        assert row["win_rate"] == 0.5
        assert row["win_rate"] + row["draw_rate"] + row["loss_rate"] == 1
        assert row["evaluation_method"] == ("mcts" if model == "alphazero" else "greedy")


def test_sweep_preserves_completed_matchups_on_interruption(tmp_path, monkeypatch):
    path = tmp_path / "sarsa/feedforward/self_play/checkpoints/episode_1000.pt"
    path.parent.mkdir(parents=True)
    path.touch()
    monkeypatch.setattr("scripts.evaluate_sweep.load_evaluation_agent", lambda *args, **kwargs: (
        None, {"algorithm": "sarsa", "model_spec": {"family": "feedforward"}, "opponent_mode": "self_play"},
    ))
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return {"wins": 1, "draws": 1, "losses": 0}

    monkeypatch.setattr("scripts.evaluate_sweep.play_games", interrupt)
    output = tmp_path / "results.json"
    with pytest.raises(KeyboardInterrupt):
        evaluate_sweep(tmp_path, output, games=2, models=["sarsa"], backbones=["feedforward"],
                       training_opponents=["self_play"], stages=[1000])
    report = json.loads(output.read_text())
    assert report["complete"] is False
    assert len(report["results"]) == 1
    assert report["results"][0]["win_rate"] == 0.5


@pytest.mark.parametrize("games", [0, 1, 3])
def test_sweep_requires_equal_seat_counts(tmp_path, games):
    with pytest.raises(ValueError, match="even integer"):
        evaluate_sweep(tmp_path, games=games)
