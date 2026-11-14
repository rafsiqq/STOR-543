# builtin

# external
import numpy as np

# internal
from src.game.elements import GameAction, GameReward, GameState
from src.rl.environment import Simulator, StepResult


class GameSimulator(Simulator):
    def transition(self, state: GameState, action: GameAction) -> StepResult:
        row, col = self._validate_action(state, action)
        board = state.board.copy()
        board[row, col] = action.player_index
        next_state = GameState(board)

        return StepResult(
            next_state=next_state,
            reward=GameReward(next_state),
            terminated=next_state.is_terminal(),
            truncated=False,
        )

    def _validate_action(self, state: GameState, action: GameAction) -> tuple[int, int]:
        if state.is_terminal():
            raise ValueError("Cannot take an action after the game has ended")
        if not isinstance(action, GameAction):
            raise ValueError("Action must be a GameAction")
        if (
            isinstance(action.player_index, (bool, np.bool_))
            or not isinstance(action.player_index, (int, np.integer))
            or action.player_index not in (1, 2)
        ):
            raise ValueError("Player index must be 1 or 2")
        if action.player_index != state.get_player_index():
            raise ValueError("Action player does not match the current player")
        if not isinstance(action.move, tuple) or len(action.move) != 2:
            raise ValueError("Move must be a pair of integer coordinates")
        
        row, col = action.move
        
        if any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            for value in (row, col)
        ):
            raise ValueError("Move coordinates must be integers")

        if not (0 <= row < state.board.shape[0] and 0 <= col < state.board.shape[1]):
            raise ValueError("Move is out of bounds")

        if state.board[row, col] != 0:
            raise ValueError("Move targets an occupied cell")
        
        return row, col
