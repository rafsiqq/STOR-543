# builtin

# external
import pytest

# internal
from src.game.train import GameTrainer, GameSelfPlayTrainer


@pytest.mark.parametrize("algorithm", ["sarsa", "alphazero"])
def test_cumulative_budget_resume_and_noop(tmp_path, algorithm):
    options = dict(model="feedforward", opponent="tactical", seed=9, plot_metrics=False)
    trainer_type = GameSelfPlayTrainer if algorithm == "alphazero" else GameTrainer
    if algorithm == "alphazero":
        options.update(games_per_round=2, batch_size=2, search_kwargs={"max_simulations": 1})
    run = trainer_type(str(tmp_path), algorithm, **options)
    run.train_until(3)
    assert run.completed_episodes == 3
    if algorithm == "alphazero":
        assert run.completed_rounds == 2
        assert run.logger.state_dict()["data"]["round/games"][-1][-1] == 1
    resumed = trainer_type(str(tmp_path), algorithm, **options, resume=True)
    resumed.train_until(4)
    assert resumed.completed_episodes == 4
    before = resumed.checkpoint_path.stat().st_mtime_ns
    resumed.train_until(4)
    assert resumed.checkpoint_path.stat().st_mtime_ns == before
    for invalid in (3, 0, True, 1.5):
        with pytest.raises(ValueError, match="num_episodes"):
            resumed.train_until(invalid)

