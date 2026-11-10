from unittest.mock import Mock

import numpy as np
import pytest

from src.game.agent.action_value_function import GameQFunction
from src.game.agent.epsilon_greedy_policy import GameEpsilonGreedyPolicy
from src.game.agent.parametrized_policy import GameParametrizedPolicy
from src.game.constants import BOARD_SIZE, WIN_COUNT, WIN_REWARD
from src.game.elements import GameAction, GameState
from src.game.environment import GameEnvironment
from src.game.train import GameTrainer


def assert_rejected_without_changes(environment, action, message):
    state = environment.current_state
    board = state.board.copy()
    representation = tuple(value.copy() for value in state.get_representation())
    history = list(environment.history)
    player = state.get_player_index()
    terminal = state.is_terminal()
    winner = state.get_win_index()

    with pytest.raises(ValueError, match=message):
        environment.step(action)

    assert environment.current_state is state
    assert len(environment.history) == len(history)
    assert all(actual is expected for actual, expected in zip(environment.history, history))
    np.testing.assert_array_equal(state.board, board)
    for actual, expected in zip(state.get_representation(), representation):
        np.testing.assert_array_equal(actual, expected)
    assert state.get_player_index() == player
    assert state.is_terminal() == terminal
    assert state.get_win_index() == winner


@pytest.mark.parametrize('move', [(-1, 0), (0, -1), (BOARD_SIZE, 0), (0, BOARD_SIZE)])
def test_out_of_bounds_move_preserves_state(move):
    environment = GameEnvironment()
    environment.reset()
    assert_rejected_without_changes(environment, GameAction(1, move), 'out of bounds')


@pytest.mark.parametrize('move', [(0.5, 0), (0, '1'), (True, 0), (0, np.bool_(False)), (0,), (0, 0, 0), None])
def test_malformed_move_preserves_state(move):
    environment = GameEnvironment()
    environment.reset()
    assert_rejected_without_changes(environment, GameAction(1, move), 'coordinates|integers')


@pytest.mark.parametrize('player', [0, -1, 3, True, 1.0, '1', None])
def test_invalid_player_preserves_state(player):
    environment = GameEnvironment()
    environment.reset()
    assert_rejected_without_changes(environment, GameAction(player, (0, 0)), 'Player index')


def test_wrong_player_and_occupied_cell_preserve_state():
    environment = GameEnvironment()
    environment.reset()
    assert_rejected_without_changes(environment, GameAction(2, (0, 0)), 'current player')
    environment.step(GameAction(1, (0, 0)))
    assert_rejected_without_changes(environment, GameAction(2, (0, 0)), 'occupied')
    assert_rejected_without_changes(environment, GameAction(1, (0, 1)), 'current player')


def test_requires_reset_and_game_action():
    environment = GameEnvironment()
    with pytest.raises(RuntimeError, match='Reset'):
        environment.step(GameAction(1, (0, 0)))
    environment.reset()
    assert_rejected_without_changes(environment, None, 'GameAction')


def test_turn_order_matches_trainer_after_every_stone():
    environment = GameEnvironment()
    state = environment.reset()
    trainer = GameTrainer.__new__(GameTrainer)
    trainer._agent = Mock()
    trainer._before_episode()
    expected_players = [1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1]

    for index, player in enumerate(expected_players[:-1]):
        assert state.get_player_index() == player == trainer._current_player
        state, _ = environment.step(GameAction(player, (index // 4, index % 4)))
        trainer._after_step()
        assert state.get_player_index() == expected_players[index + 1] == trainer._current_player


@pytest.mark.parametrize('player', [1, 2])
@pytest.mark.parametrize('length', [WIN_COUNT, WIN_COUNT + 1])
@pytest.mark.parametrize('start,direction', [
    ((0, 0), (0, 1)), ((BOARD_SIZE - 1, BOARD_SIZE - 1), (0, -1)),
    ((0, 0), (1, 0)), ((BOARD_SIZE - 1, BOARD_SIZE - 1), (-1, 0)),
    ((0, 0), (1, 1)), ((BOARD_SIZE - 1, 0), (-1, 1)),
    ((3, 4), (0, 1)), ((3, 4), (1, 0)), ((3, 4), (1, 1)), ((10, 4), (-1, 1)),
])
def test_wins_in_all_directions_and_at_edges(player, length, start, direction):
    board = np.zeros((BOARD_SIZE, BOARD_SIZE))
    for offset in range(length):
        board[start[0] + offset * direction[0], start[1] + offset * direction[1]] = player
    state = GameState(board)
    assert state.is_terminal()
    assert state.get_win_index() == player
    assert state.get_valid_actions() == []
    assert state.get_valid_actions(player) == []


@pytest.mark.parametrize('direction', [(0, 1), (1, 0), (1, 1), (-1, 1)])
@pytest.mark.parametrize('pattern', [[1] * 5, [1, 1, 1, 0, 1, 1, 1], [1, 1, 1, 2, 1, 1, 1]])
def test_short_interrupted_and_mixed_lines_are_not_wins(direction, pattern):
    board = np.zeros((BOARD_SIZE, BOARD_SIZE))
    for offset, player in enumerate(pattern):
        board[8 + offset * direction[0], 4 + offset * direction[1]] = player
    state = GameState(board)
    assert not state.is_terminal()
    assert state.get_win_index() is None


def test_win_on_first_stone_prevents_second_stone_and_reset_reopens_game():
    environment = GameEnvironment()
    environment.reset()
    # Five black stones and six scattered white stones: Black starts a new turn.
    moves = [(0, 0), (2, 0), (2, 1), (0, 1), (0, 2), (2, 2),
             (4, 0), (0, 3), (0, 4), (4, 1), (4, 2)]
    for move in moves:
        environment.step(GameAction(environment.current_state.get_player_index(), move))
    state, reward = environment.step(GameAction(1, (0, 5)))
    assert state.is_terminal()
    assert state.get_win_index() == 1
    assert reward == WIN_REWARD
    assert_rejected_without_changes(environment, GameAction(1, (0, 6)), 'game has ended')
    assert_rejected_without_changes(environment, GameAction(2, (8, 8)), 'game has ended')

    state = environment.reset()
    assert not state.is_terminal()
    assert state.get_player_index() == 1
    assert len(environment.history) == 1
    environment.step(GameAction(1, (0, 0)))


def test_draw_prevents_further_moves():
    environment = GameEnvironment()
    environment.reset()
    environment.current_state = GameState(np.array([[1, 2], [2, 1]]))
    assert_rejected_without_changes(environment, GameAction(1, (0, 0)), 'game has ended')


def test_legal_actions_features_and_history_after_multiple_moves():
    environment = GameEnvironment()
    state = environment.reset()
    snapshots = []
    for move in [(0, 0), (1, 1), (1, 2), (0, 1), (0, 2)]:
        snapshots.append((state, state.board.copy(), tuple(x.copy() for x in state.get_representation())))
        player = state.get_player_index()
        actions = state.get_valid_actions()
        assert {action.move for action in actions} == set(map(tuple, np.argwhere(state.board == 0)))
        assert all(action.player_index == player for action in actions)
        assert all(action.player_index == 2 for action in state.get_valid_actions(2))
        state, _ = environment.step(GameAction(player, move))
        empty, black, white = state.get_representation()
        np.testing.assert_allclose(empty, [np.count_nonzero(state.board == 0) / state.board.size])
        np.testing.assert_array_equal(black, (state.board.flatten() == 1).astype(np.float32))
        np.testing.assert_array_equal(white, (state.board.flatten() == 2).astype(np.float32))
    for old_state, board, features in snapshots:
        np.testing.assert_array_equal(old_state.board, board)
        for actual, expected in zip(old_state.get_representation(), features):
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('mode', ['policy', 'greedy', 'exploration'])
def test_policies_produce_legal_dataclass_actions_and_gradients(mode):
    environment = GameEnvironment()
    state = environment.reset()
    state, _ = environment.step(GameAction(1, (0, 0)))
    if mode == 'policy':
        policy = GameParametrizedPolicy(player_index=2)
    else:
        q_function = GameQFunction(player_index=2)
        policy = GameEpsilonGreedyPolicy(
            player_index=2, q_function=q_function, epsilon=1.0 if mode == 'exploration' else 0.0
        )

    action = policy.choose_action(state)
    assert action in state.get_valid_actions()
    if mode == 'policy':
        assert np.isfinite(policy.get_eligibility(state, action)).all()
    else:
        assert np.isfinite(q_function.evaluate(state, action))
        assert np.isfinite(q_function.get_gradient(state, action)).all()
    current, _ = environment.step(action)
    assert current.board[action.move] == 2
