import unittest

import numpy as np

from src.game.constants import BOARD_SIZE, DRAW_REWARD, LOSS_REWARD, WIN_COUNT, WIN_REWARD
from src.game.elements import GameAction, GameState
from src.game.elements.reward import GameRewardSignal
from src.game.environment import GameEnvironment


class GameElementsTests(unittest.TestCase):
    def test_generated_action_can_step_without_mutating_previous_state(self):
        environment = GameEnvironment()
        previous = environment.reset()
        action = previous.get_valid_actions()[0]

        current, reward = environment.step(action)

        self.assertEqual(action, GameAction(player_index=1, move=(0, 0)))
        self.assertEqual(current.board[action.move], 1)
        self.assertEqual(previous.board[action.move], 0)
        self.assertFalse(current.is_terminal())
        self.assertEqual(reward, 0.0)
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

        current, reward = environment.step(GameAction(1, (0, WIN_COUNT - 1)))

        self.assertTrue(current.is_terminal())
        self.assertTrue(environment.is_episode_over())
        self.assertEqual(current.get_win_index(), 1)
        self.assertEqual(reward, WIN_REWARD)
        self.assertEqual(
            GameRewardSignal().get_reward(current, current, GameAction(2, (1, 0))),
            LOSS_REWARD,
        )

    def test_full_board_is_terminal_draw(self):
        previous = GameState(board=np.array([[1, 2], [2, 0]]))
        current = GameState(board=np.array([[1, 2], [2, 1]]))

        self.assertFalse(previous.is_terminal())
        self.assertTrue(current.is_terminal())
        self.assertIsNone(current.get_win_index())
        self.assertEqual(current.get_valid_actions(), [])
        self.assertEqual(
            GameRewardSignal().get_reward(previous, current, GameAction(1, (1, 1))),
            DRAW_REWARD,
        )

if __name__ == '__main__':
    unittest.main()
