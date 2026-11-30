# builtin

# external
import numpy as np
import pytest
import torch
import yaml

# internal
from scripts.train import main
from src.game.agent import GameAgent
from src.game.collect import GameCollector, GameTrajectoryAdapter
from src.game.constants import BOARD_SIZE
from src.game.elements import GameState
from src.game.learn import GameTransitionEncoder, ShapedTransitionEncoder, position_potential
from src.game.models import build_model
from src.game.train import GameTrainer
from src.rl.agent.selection import PolicySampling


def state_with(black=(), white=()):
    board = np.zeros((BOARD_SIZE, BOARD_SIZE))
    for cell in black:
        board[cell] = 1
    for cell in white:
        board[cell] = 2
    return GameState(board)


def test_potential_is_zero_sum_bounded_and_zero_when_nothing_is_at_stake():
    state = state_with(black=[(6, 4), (6, 5), (6, 6)], white=[(2, 2), (9, 9)])
    assert position_potential(state_with(), 1, 0.3) == 0
    assert position_potential(state, 1, 0.3) == -position_potential(state, 2, 0.3) > 0
    crowded = state_with(black=[(row, col) for row in (1, 4, 7, 10) for col in range(4)], white=[(12, 12)])
    assert 0 < position_potential(crowded, 1, 0.3) <= 0.3


def test_potential_is_zero_at_terminal_states():
    won = state_with(black=[(6, col) for col in range(6)], white=[(0, col) for col in range(5)])
    assert won.is_terminal()
    assert position_potential(won, 1, 0.3) == position_potential(won, 2, 0.3) == 0


def test_extending_a_line_raises_potential_and_blocking_it_raises_the_blockers():
    three = state_with(black=[(6, 4), (6, 5), (6, 6)], white=[(0, 0), (12, 12)])
    four = state_with(black=[(6, 4), (6, 5), (6, 6), (6, 7)], white=[(0, 0), (12, 12), (0, 12)])
    blocked = state_with(black=[(6, 4), (6, 5), (6, 6), (6, 7)], white=[(0, 0), (12, 12), (6, 8)])
    assert position_potential(four, 1, 0.3) > position_potential(three, 1, 0.3)
    assert position_potential(blocked, 2, 0.3) > position_potential(four, 2, 0.3)


def test_shaped_rewards_telescope_to_the_outcome_minus_the_starting_potential():
    torch.manual_seed(0)
    collector = GameCollector(GameAgent(build_model("actor_critic"), PolicySampling(), generator=torch.Generator().manual_seed(2)))
    collector.reset()
    collector.collect_trajectory(lambda steps, state: False)
    transitions = collector.get_trajectory(GameTrajectoryAdapter())
    plain, shaped = GameTransitionEncoder(), ShapedTransitionEncoder(scale=0.3, discount=1.0)
    for player in (1, 2):
        own = [transition for transition in transitions if transition.player_index == player]
        raw = sum(plain.encode(transition, episode_id=0).reward for transition in own)
        total = sum(shaped.encode(transition, episode_id=0).reward for transition in own)
        assert total == pytest.approx(raw - position_potential(own[0].state, player, 0.3), abs=1e-9)
    assert any(
        shaped.encode(transition, episode_id=0).reward != plain.encode(transition, episode_id=0).reward
        for transition in transitions
    )


@pytest.mark.parametrize("scale", [0, -1, float("inf"), True, "0.3"])
def test_invalid_scales_rejected(scale):
    with pytest.raises(ValueError):
        ShapedTransitionEncoder(scale=scale, discount=0.99)


def test_trainer_resumes_exactly_with_shaping_and_records_it(tmp_path):
    output = str(tmp_path / "run")
    options = {"seed": 7, "plot_metrics": False, "shaping_kwargs": {"scale": 0.3}}
    control = GameTrainer(output, "actor_critic", **options)
    assert isinstance(control.encode_transition.__self__, ShapedTransitionEncoder)
    assert control.encode_transition.__self__.discount == control.learner.discount
    control.run_train_episode()
    control.save_results()
    control.run_train_episode()
    resumed = GameTrainer(output, "actor_critic", **{**options, "seed": 99, "resume": True})
    resumed.run_train_episode()
    for name, value in control.learner.model.state_dict().items():
        torch.testing.assert_close(resumed.learner.model.state_dict()[name], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match="does not match"):
        GameTrainer(output, "actor_critic", seed=7, plot_metrics=False, resume=True)


def test_yaml_config_accepts_shaping_options(tmp_path):
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump({
        "save_path": str(tmp_path / "run"), "algorithm": "sarsa", "num_episodes": 1, "plot_metrics": False,
        "shaping_kwargs": {"scale": 0.2},
    }))
    main([str(path)])
    checkpoint = torch.load(tmp_path / "run" / "checkpoint.pt", weights_only=True)
    assert checkpoint["metadata"]["shaping"] == {"scale": 0.2}
