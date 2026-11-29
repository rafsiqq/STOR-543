# builtin

# external
import pytest
import torch

# internal
from scripts.evaluate import evaluate
from src.game.train import GameTrainer


def make_checkpoint(path, algorithm="dqn"):
    trainer = GameTrainer(str(path), algorithm, plot_metrics=False)
    with torch.no_grad():
        for parameter in trainer.learner.model.parameters():
            parameter.zero_()
    trainer.save_results()
    return trainer.checkpoint_path


@pytest.mark.parametrize("algorithm", ["dqn", "sarsa", "sarsa_lambda", "actor_critic", "ppo"])
def test_evaluate_plays_from_both_seats_and_counts_results(tmp_path, algorithm):
    checkpoint = make_checkpoint(tmp_path / algorithm, algorithm=algorithm)
    results = evaluate(checkpoint, games=2, seed=5)
    assert sum(results.values()) == 2
    assert set(results) == {"wins", "draws", "losses"}


def test_evaluate_requires_at_least_two_games(tmp_path):
    with pytest.raises(ValueError, match="at least two"):
        evaluate(tmp_path / "missing.pt", games=1)


def test_evaluate_rejects_checkpoints_that_cannot_choose_moves(tmp_path):
    checkpoint = make_checkpoint(tmp_path / "td_lambda", algorithm="td_lambda")
    with pytest.raises(ValueError, match="no policy or action-value head"):
        evaluate(checkpoint, games=2)
