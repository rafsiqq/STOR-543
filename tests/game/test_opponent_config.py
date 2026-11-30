# builtin

# external
import pytest
import torch

# internal
from src.game.agent.opponent import MixedOpponentAgent, OpponentDecision
from src.game.train import GameTrainer
from src.game.train import GameSelfPlayTrainer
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


def test_default_tactical_mistake_rate_decays_by_completed_games(tmp_path):
    run = GameTrainer(str(tmp_path), "sarsa", model="feedforward", opponent="tactical", plot_metrics=False)
    agent = run.collector.agent
    assert agent.opponent.mistake_rate == 0.8
    for completed in range(1, 2601):
        expected = 0.8 * max(0.0, 1.0 - (completed - 1) / 2500)
        agent.start_episode()
        assert agent.opponent.mistake_rate == pytest.approx(expected)
        agent.update_mistake_rate()
        if completed in (1250, 2500, 2600):
            assert agent.opponent.mistake_rate == pytest.approx(0.4 if completed == 1250 else 0.0)


def test_explicit_mistake_rate_remains_constant(tmp_path):
    run = GameTrainer(str(tmp_path), "sarsa", model="feedforward", opponent="tactical",
                      opponent_kwargs={"mistake_rate": 0.5}, plot_metrics=False)
    agent = run.collector.agent
    agent.episodes = 3000
    agent.update_mistake_rate()
    assert agent.opponent.mistake_rate == 0.5


def test_custom_schedule_interpolates_to_nonzero_final_rate(tmp_path):
    run = GameTrainer(str(tmp_path), "sarsa", model="feedforward", opponent="tactical",
                      opponent_kwargs=dict(mistake_rate=0.6, mistake_rate_final=0.2, mistake_rate_episodes=100),
                      plot_metrics=False)
    agent = run.collector.agent
    for completed, expected in [(0, 0.6), (50, 0.4), (100, 0.2), (200, 0.2)]:
        state = agent.state_dict() | {"episodes": completed}
        agent.load_state_dict(state)
        assert agent.opponent.mistake_rate == pytest.approx(expected)


@pytest.mark.parametrize("options", [
    {"mistake_rate_final": -0.1}, {"mistake_rate_final": 0.9},
    {"mistake_rate_final": True}, {"mistake_rate_final": float("nan")},
    {"mistake_rate_episodes": 0}, {"mistake_rate_episodes": True},
    {"mistake_rate_episodes": 1.5},
])
def test_invalid_mistake_rate_schedules_rejected(tmp_path, options):
    with pytest.raises(ValueError, match="mistake_rate"):
        GameTrainer(str(tmp_path), "sarsa", model="feedforward", opponent="tactical",
                    opponent_kwargs=options, plot_metrics=False)


@pytest.mark.parametrize("family", ["feedforward", "resnet"])
def test_search_tactical_samples_and_resume(tmp_path, family):
    options = dict(model=family, opponent="tactical", seed=5, batch_size=2,
                   search_kwargs={"max_simulations": 1}, plot_metrics=False)
    run = GameSelfPlayTrainer(tmp_path, **options)
    run.run_train_round()
    records = run.collector.trajectory
    samples = run.collector.get_trajectory(run.trajectory_adapter)
    assert 0 < len(samples) < len(records)
    for sample in samples:
        assert sample.player_index != run.collector.agent.opponent_seat
        assert sample.outcome == records[-1].result.reward.get_reward_for(sample.player_index)
        assert sum(sample.policy_target.values()) == pytest.approx(1)
        assert set(sample.policy_target) <= set(sample.state.get_valid_actions())
    run.save_results()
    expected = run.run_train_round()
    restored = GameSelfPlayTrainer(tmp_path, **options, resume=True)
    assert restored.run_train_round() == expected
    assert restored.collector.agent.state_dict() == run.collector.agent.state_dict()
    for name, value in run.learner.model.state_dict().items():
        torch.testing.assert_close(restored.learner.model.state_dict()[name], value, rtol=0, atol=0)
