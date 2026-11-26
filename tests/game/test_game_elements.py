# builtin
import unittest

# external
import numpy as np

# internal
from src.game.constants import BOARD_SIZE, DRAW_REWARD, LOSS_REWARD, WIN_COUNT, WIN_REWARD
from src.game.elements import GameAction, GameState
from src.game.elements.reward import GameReward
from src.game.environment import GameEnvironment, GameSimulator
from src.rl.plan import SimulationSession


class GameElementsTests(unittest.TestCase):
    def test_generated_action_can_step_without_mutating_previous_state(self):
        environment = GameEnvironment()
        previous = environment.reset()
        action = previous.get_valid_actions()[0]

        result = environment.step(action)
        current, reward = result.next_state, result.reward

        self.assertEqual(action, GameAction(player_index=1, move=(0, 0)))
        self.assertEqual(current.board[action.move], 1)
        self.assertEqual(previous.board[action.move], 0)
        self.assertFalse(current.is_terminal())
        self.assertEqual(reward.get_reward_for(1), 0.0)
        self.assertEqual(reward.get_reward_for(2), 0.0)
        np.testing.assert_array_equal(
            current.get_representation()[1], (current.board.flatten() == 1).astype(np.float32)
        )

    def test_winning_move_sets_terminal_state_and_reward(self):
        environment = GameEnvironment()
        board = np.zeros((BOARD_SIZE, BOARD_SIZE))
        board[0, :WIN_COUNT - 1] = 1
        board[2, :3] = 2
        board[4, :3] = 2
        environment.current_state = GameState(board=board)
        previous = environment.current_state

        result = environment.step(GameAction(1, (0, WIN_COUNT - 1)))
        current, reward = result.next_state, result.reward

        self.assertTrue(current.is_terminal())
        self.assertTrue(environment.is_episode_over())
        self.assertEqual(current.get_win_index(), 1)
        self.assertEqual(reward.get_reward_from(previous, GameAction(1, (0, WIN_COUNT - 1))), WIN_REWARD)
        self.assertEqual(
            reward.get_reward_for(2),
            LOSS_REWARD,
        )

    def test_full_board_is_terminal_draw(self):
        previous = GameState(board=np.array([[1, 2], [2, 0]]))
        current = GameState(board=np.array([[1, 2], [2, 1]]))

        self.assertFalse(previous.is_terminal())
        self.assertTrue(current.is_terminal())
        self.assertIsNone(current.get_win_index())
        self.assertEqual(current.get_valid_actions(), [])
        reward = GameReward(current)
        self.assertEqual(reward.get_reward_for(1), DRAW_REWARD)
        self.assertEqual(reward.get_reward_for(2), DRAW_REWARD)

if __name__ == '__main__':
    unittest.main()


def test_state_snapshots_protect_board_and_cached_features():
    board = np.zeros((BOARD_SIZE, BOARD_SIZE))
    state = GameState(board)
    board[0, 0] = 1
    assert state.board[0, 0] == 0
    with np.testing.assert_raises(ValueError):
        state.board[0, 0] = 1
    with np.testing.assert_raises(ValueError):
        state.board.setflags(write=True)
    for feature in state.get_representation():
        with np.testing.assert_raises(ValueError):
            feature[0] = 3


def test_state_keys_ignore_board_dtype_and_memory_layout():
    board = np.array([[1, 2], [0, 0]], dtype=np.int8)
    expected = GameState(board).get_state_key()
    for dtype in (np.int8, np.int64, np.float32, np.float64):
        equivalent = np.asfortranarray(board.astype(dtype))
        assert GameState(equivalent).get_state_key() == expected


def test_state_keys_distinguish_positions_and_board_shapes():
    state = GameState(np.array([[1, 2], [0, 0]]))
    assert state.get_state_key() != GameState(np.array([[2, 1], [0, 0]])).get_state_key()
    assert state.get_state_key() != GameState(np.array([[1, 2, 0, 0]])).get_state_key()


def test_state_keys_merge_different_placement_orders():
    simulator = GameSimulator()
    root = GameState(np.array([[1, 0], [0, 0]]))
    first = GameAction(2, (0, 1))
    second = GameAction(2, (1, 0))
    left = simulator.transition(simulator.transition(root, first).next_state, second).next_state
    right = simulator.transition(simulator.transition(root, second).next_state, first).next_state
    assert left.get_state_key() == right.get_state_key()
    assert left.get_state_key() != root.get_state_key()


def test_simulation_branches_leave_live_environment_unchanged():
    environment = GameEnvironment()
    root = environment.reset()
    session = SimulationSession(GameSimulator())
    session.set_tracking_state(root)
    first = session.model_step(GameAction(1, (0, 0)))
    assert environment.current_state is root
    assert root.board[0, 0] == 0
    assert first.next_state.board[0, 0] == 1
    assert session.tracking_state is first.next_state
    session.set_tracking_state(root)
    second = session.model_step(GameAction(1, (1, 1)))
    assert second.next_state.board[0, 0] == 0
    assert first.next_state.board[1, 1] == 0


def test_action_encoding_and_masks_use_the_same_board_indices():
    environment = GameEnvironment()
    environment.reset()
    state = environment.step(GameAction(1, (0, 0))).next_state
    mask = state.get_legal_action_mask()
    assert mask.shape == (BOARD_SIZE ** 2,)
    assert not mask[0]
    for action in state.get_valid_actions():
        index = action.flattened_index()
        assert mask[index]
        assert GameAction.from_flattened_index(2, index) == action
