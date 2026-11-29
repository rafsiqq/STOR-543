# builtin

# external
import numpy as np
import pytest
import torch
import yaml
from fastapi.testclient import TestClient

# internal
from scripts.evaluate import evaluate
from scripts.train import main
from src.display.server import create_app
from src.game.agent import GameAgent, MixedOpponentAgent, OpponentDecision, TacticalAgent
from src.game.agent.tactical import stones_left_in_turn, winning_windows
from src.game.constants import BOARD_SIZE
from src.game.elements import GameState
from src.game.environment import GameEnvironment
from src.game.models import GameLinearModel
from src.game.train import GameTrainer
from src.rl.agent.selection import UniformRandom


def board_with(mine=(), theirs=()):
    board = np.zeros((BOARD_SIZE, BOARD_SIZE))
    for cell in mine:
        board[cell] = 1
    for cell in theirs:
        board[cell] = 2
    return board


def choose(board, stones_left=2, **options):
    return divmod(TacticalAgent(**options).choose(board, 1, stones_left), BOARD_SIZE)


def test_windows_cover_every_line_of_six_and_turns_alternate_in_pairs():
    assert winning_windows(BOARD_SIZE).shape == (2 * 13 * 8 + 2 * 8 * 8, 6)
    assert winning_windows(5).shape == (0, 6)
    assert [stones_left_in_turn(count) for count in range(7)] == [1, 2, 1, 2, 1, 2, 1]


def test_completes_six_with_one_stone():
    board = board_with(mine=[(4, col) for col in range(3, 8)], theirs=[(4, 2)])
    assert choose(board, stones_left=1) == (4, 8)


def test_uses_both_stones_of_a_turn_to_complete_six():
    board = board_with(mine=[(col, col) for col in range(4)], theirs=[(9, 0), (9, 1), (9, 2), (9, 3)])
    first = choose(board, stones_left=2)
    assert first in [(4, 4), (5, 5)]
    board[first] = 1
    assert choose(board, stones_left=1) == ({(4, 4), (5, 5)} - {first}).pop()


def test_does_not_start_a_win_it_cannot_finish_this_turn():
    board = board_with(mine=[(0, col) for col in range(4)], theirs=[(6, col) for col in range(5)])
    assert choose(board, stones_left=1) == (6, 5)


def test_blocks_the_cell_that_stops_the_most_threats():
    board = board_with(theirs=[(6, col) for col in range(5)], mine=[(0, 0), (12, 12)])
    assert choose(board) == (6, 5)


@pytest.mark.parametrize("direction", [(0, 1), (1, 0), (1, 1), (1, -1)])
def test_blocks_open_fours_in_every_direction(direction):
    d_row, d_col = direction
    line = [(4 + step * d_row, 6 + step * d_col) for step in range(4)]
    ends = {(4 - d_row, 6 - d_col), (4 + 4 * d_row, 6 + 4 * d_col)}
    board = board_with(theirs=line, mine=[(0, 0), (12, 12), (0, 12)])
    first = choose(board)
    assert first in ends
    board[first] = 1
    board[choose(board, stones_left=1)] = 1
    cells = board.reshape(-1)[winning_windows(BOARD_SIZE)]
    assert not (((cells == 2).sum(axis=1) >= 4) & ((cells == 1).sum(axis=1) == 0)).any()


def test_winning_takes_priority_over_blocking():
    board = board_with(mine=[(2, col) for col in range(1, 6)], theirs=[(8, col) for col in range(1, 6)])
    assert choose(board, stones_left=1) in [(2, 0), (2, 6)]


def test_opens_near_the_centre_and_handles_boards_without_winning_lines():
    assert all(5 <= index <= 7 for index in choose(board_with(), stones_left=1))
    assert 0 <= TacticalAgent().choose(np.zeros((3, 3)), 1, 1) < 9
    with pytest.raises(ValueError):
        TacticalAgent().choose(np.ones((3, 3)), 1, 1)


def test_mistakes_are_uniform_random_and_reproducible():
    board = board_with(theirs=[(6, col) for col in range(5)])
    def moves(seed):
        agent = TacticalAgent(mistake_rate=1.0, generator=torch.Generator().manual_seed(seed))
        return [agent.choose(board, 1, 2) for _ in range(30)]
    assert moves(1) == moves(1)
    assert len(set(moves(1))) > 10
    for rate in (-0.1, 1.5, True):
        with pytest.raises(ValueError):
            TacticalAgent(mistake_rate=rate)


def test_beats_the_random_player_from_both_seats():
    tactical = TacticalAgent(generator=torch.Generator().manual_seed(0))
    random = GameAgent(GameLinearModel(action_value=True), UniformRandom(), generator=torch.Generator().manual_seed(1))
    environment = GameEnvironment()
    for game in range(10):
        seat = 1 + game % 2
        environment.reset()
        while not environment.is_episode_over():
            state = environment.get_current_state()
            agent = tactical if state.get_player_index() == seat else random
            environment.step(agent.act(state, mode="evaluate").action_taken)
        assert environment.get_current_state().get_win_index() == seat


def test_trainer_learns_only_from_its_own_seat_against_the_opponent(tmp_path):
    trainer = GameTrainer(
        str(tmp_path / "run"), "actor_critic", seed=3, plot_metrics=False,
        opponent_kwargs={"type": "tactical", "rate": 1.0},
    )
    assert isinstance(trainer.collector.agent, MixedOpponentAgent)
    seats = set()
    for _ in range(4):
        updates = trainer.learner_updates
        metrics = trainer.run_train_episode()
        seat = trainer.collector.agent.opponent_seat
        seats.add(seat)
        records = trainer.collector.trajectory
        opponent_moves = [record for record in records if isinstance(record.decision, OpponentDecision)]
        assert all(record.state.get_player_index() == seat for record in opponent_moves)
        assert trainer.learner_updates - updates == len(records) - len(opponent_moves)
        assert metrics["result_vs_opponent"] == metrics[f"episode_reward/player_{3 - seat}"] == -1.0
    assert seats <= {1, 2}


def test_opponent_rate_mixes_self_play_and_opponent_games(tmp_path):
    trainer = GameTrainer(
        str(tmp_path / "run"), "sarsa", seed=11, plot_metrics=False,
        opponent_kwargs={"type": "tactical", "rate": 0.5, "mistake_rate": 0.5},
    )
    kinds = set()
    for _ in range(8):
        metrics = trainer.run_train_episode()
        kinds.add("result_vs_opponent" in metrics)
        assert ("result_vs_opponent" in metrics) == (trainer.collector.agent.opponent_seat is not None)
    assert kinds == {True, False}


def test_checkpoint_resume_matches_uninterrupted_training_with_an_opponent(tmp_path):
    output = str(tmp_path / "run")
    options = {
        "seed": 7, "plot_metrics": False,
        "opponent_kwargs": {"type": "tactical", "rate": 0.5, "mistake_rate": 0.3},
        "environment_kwargs": {"random_opening_stones": 4},
    }
    control = GameTrainer(output, "actor_critic", **options)
    control.run_train_episode()
    control.save_results()
    control.run_train_episode()
    resumed = GameTrainer(output, "actor_critic", **{**options, "seed": 99, "resume": True})
    resumed.run_train_episode()
    assert resumed.environment_steps == control.environment_steps
    assert resumed.logger.state_dict() == control.logger.state_dict()
    for name, value in control.learner.model.state_dict().items():
        torch.testing.assert_close(resumed.learner.model.state_dict()[name], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match="does not match"):
        GameTrainer(output, "actor_critic", seed=7, plot_metrics=False, resume=True)


@pytest.mark.parametrize("options", [
    {"type": "random"}, {"rate": 0.5}, {"type": "tactical", "rate": 0.0}, {"type": "tactical", "mistake_rate": 2.0},
])
def test_invalid_opponent_options_rejected(tmp_path, options):
    with pytest.raises(ValueError):
        GameTrainer(str(tmp_path / "run"), "sarsa", plot_metrics=False, opponent_kwargs=options)


def test_yaml_config_accepts_opponent_options(tmp_path):
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump({
        "save_path": str(tmp_path / "run"), "algorithm": "sarsa", "num_episodes": 1, "plot_metrics": False,
        "opponent_kwargs": {"type": "tactical", "rate": 1.0},
    }))
    main([str(path)])
    checkpoint = torch.load(tmp_path / "run" / "checkpoint.pt", weights_only=True)
    assert checkpoint["metadata"]["opponent"] == {"type": "tactical", "rate": 1.0}


def test_evaluation_against_the_tactical_opponent(tmp_path):
    trainer = GameTrainer(str(tmp_path / "run"), "dqn", plot_metrics=False)
    trainer.save_results()
    results = evaluate(trainer.checkpoint_path, games=4, opponent="tactical")
    assert results == {"wins": 0, "draws": 0, "losses": 4}
    assert sum(evaluate(trainer.checkpoint_path, games=2, opponent="tactical", mistake_rate=1.0).values()) == 2
    with pytest.raises(ValueError):
        evaluate(trainer.checkpoint_path, games=2, opponent="expert")


def test_browser_route_plays_tactical_moves_for_both_colours(tmp_path):
    routes = tmp_path / "routes"
    routes.mkdir()
    with TestClient(create_app(routes)) as client:
        catalog = {method["id"]: method for method in client.get("/api/methods").json()}
        assert catalog["tactical"]["route"] == "/api/move/tactical"
        board = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        for col in range(5):
            board[6][col] = 1
        reply = client.post("/api/move/tactical", json={"board": board, "current_player": -1, "stones_left": 2})
        assert reply.json() == {"action": 6 * BOARD_SIZE + 5}
        reply = client.post("/api/move/tactical", json={"board": board, "current_player": 1, "stones_left": 1})
        assert reply.json() == {"action": 6 * BOARD_SIZE + 5}
        full = [[1] * 3 for _ in range(3)]
        assert client.post("/api/move/tactical", json={
            "board": full, "current_player": 1, "stones_left": 1,
        }).json() == {"action": None}


def mixed(**options):
    model = GameLinearModel(policy=True, value=True)
    generator = torch.Generator().manual_seed(0)
    from src.rl.agent.selection import PolicySampling
    agent = GameAgent(model, PolicySampling(), generator=generator)
    return MixedOpponentAgent(agent, TacticalAgent(generator=generator), **options)


def test_move_share_splices_tactical_and_self_policy_stones_into_the_opposing_seat():
    threat = GameState(board_with(mine=[(6, col) for col in range(5)], theirs=[(0, 0), (12, 12), (0, 12), (12, 0)]))
    assert threat.get_player_index() == 2
    blocks = {(6, 5)}
    def block_rate(share):
        agent = mixed(rate=1.0, move_share=share)
        agent.opponent_seat = 2
        decisions = [agent.act(threat) for _ in range(200)]
        assert all(isinstance(decision, OpponentDecision) for decision in decisions)
        return sum(decision.action_taken.move in blocks for decision in decisions) / 200
    assert block_rate(1.0) == 1.0
    assert block_rate(0.0) < 0.1
    assert 0.3 < block_rate(0.5) < 0.7


def test_move_share_follows_the_smoothed_result_and_ignores_lucky_streaks():
    options = {"rate": 1.0, "move_share": 0.1, "share_gain": 0.05, "share_smoothing": 0.1, "max_move_share": 0.6}
    agent = mixed(**options)
    for result in (1, 1, 1, -1, -1, -1, -1, -1):
        agent.record_result(result)
    assert agent.move_share == 0.1 and agent.smoothed_result < 0
    for _ in range(10):
        agent.record_result(1)
    slow = agent.move_share
    assert 0.1 < slow < 0.2
    for _ in range(10):
        agent.record_result(1)
    assert agent.move_share - slow > slow - 0.1
    held = agent.move_share
    for _ in range(40):
        agent.record_result(-1)
    assert agent.move_share >= held
    for _ in range(400):
        agent.record_result(1)
    assert agent.move_share == pytest.approx(0.6)
    restored = mixed(**options)
    restored.load_state_dict(agent.state_dict())
    assert restored.state_dict() == agent.state_dict()


def test_share_floor_rises_with_run_progress_and_performance_can_exceed_it():
    options = {"rate": 1.0, "move_share": 0.1, "share_floor": 0.5, "share_floor_episodes": 40, "share_gain": 0.05, "share_smoothing": 0.5}
    losing = mixed(**options)
    shares = []
    for _ in range(60):
        losing.start_episode()
        losing.record_result(-1)
        shares.append(losing.move_share)
    assert shares[0] == pytest.approx(0.11) and shares[19] == pytest.approx(0.3)
    assert shares[39:] == [pytest.approx(0.5)] * 21
    winning = mixed(**options)
    for _ in range(20):
        winning.start_episode()
        winning.record_result(1)
    assert winning.move_share > shares[19]
    restored = mixed(**options)
    restored.load_state_dict(losing.state_dict())
    assert restored.state_dict() == losing.state_dict() and restored.episodes == 60


@pytest.mark.parametrize("options", [
    {"share_floor": 1.5}, {"share_floor": 0.5, "max_move_share": 0.3, "move_share": 0.1}, {"share_floor_episodes": 0},
    {"move_share": 1.5}, {"move_share": 0.5, "max_move_share": 0.2}, {"share_gain": -0.1},
    {"share_smoothing": 0.0}, {"share_target": 2.0}, {"max_move_share": 0.0, "move_share": 0.0},
])
def test_invalid_mixing_options_rejected(options):
    with pytest.raises(ValueError):
        mixed(**options)


def test_curriculum_trains_logs_and_resumes_exactly(tmp_path):
    output = str(tmp_path / "run")
    options = {
        "seed": 5, "plot_metrics": False,
        "opponent_kwargs": {
            "type": "tactical", "rate": 1.0, "move_share": 0.0, "share_gain": 0.25,
            "share_smoothing": 0.5, "share_target": -1.0,
        },
    }
    control = GameTrainer(output, "actor_critic", **options)
    for _ in range(3):
        control.run_train_episode()
    shares = [entry[-1] for entry in control.logger.state_dict()["data"]["opponent_move_share"]]
    assert len(shares) == 3 and shares == sorted(shares)
    assert len(control.logger.state_dict()["data"]["smoothed_result_vs_opponent"]) == 3
    control.save_results()
    control.run_train_episode()
    resumed = GameTrainer(output, "actor_critic", **{**options, "seed": 99, "resume": True})
    assert resumed.collector.agent.move_share == shares[-1] or resumed.collector.agent.move_share >= shares[-1]
    resumed.run_train_episode()
    assert resumed.collector.agent.state_dict() == control.collector.agent.state_dict()
    assert resumed.logger.state_dict() == control.logger.state_dict()
    for name, value in control.learner.model.state_dict().items():
        torch.testing.assert_close(resumed.learner.model.state_dict()[name], value, rtol=0, atol=0)
