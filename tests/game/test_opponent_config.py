# builtin

# external
import pytest

# internal
from src.game.agent.opponent import MixedOpponentAgent, OpponentDecision
from src.game.train import GameTrainer
from src.game.train.opponent import opponent_options


@pytest.mark.parametrize("mode,options", [
    ("other", {}), ("self_play", {"mistake_rate": 0}),
    ("tactical", {"rate": 0.5}), ("tactical", {"type": "tactical"}),
])
def test_invalid_opponent_configuration(mode, options):
    with pytest.raises(ValueError, match="opponent"):
        opponent_options(mode, options)


def test_tactical_owns_a_full_randomized_seat_and_filters_updates(tmp_path):
    run = GameTrainer(str(tmp_path), "sarsa", model="feedforward", opponent="tactical", seed=8, plot_metrics=False)
    agent = run.collector.agent
    assert isinstance(agent, MixedOpponentAgent)
    seats = set()
    for _ in range(12):
        agent.start_episode()
        seats.add(agent.opponent_seat)
        assert agent.move_share == agent.rate == 1
    assert seats == {1, 2}
    run.run_train_episode()
    records = run.collector.trajectory
    assert any(isinstance(record.decision, OpponentDecision) for record in records)
    transitions = run.collector.get_trajectory(run.adapter)
    assert transitions
    assert all(transition.player_index != agent.opponent_seat for transition in transitions)
    assert run._checkpoint_metadata()["opponent_mode"] == "tactical"


def test_self_play_has_no_opponent_wrapper(tmp_path):
    run = GameTrainer(str(tmp_path), "sarsa", model="feedforward", opponent="self_play", plot_metrics=False)
    assert not isinstance(run.collector.agent, MixedOpponentAgent)
