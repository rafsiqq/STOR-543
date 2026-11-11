# builtin

# external
import numpy as np

# internal
from src.game.elements.action import GameAction
from src.game.elements.reward import GameReward
from src.game.elements.state import GameState
from src.rl.environment.environment import EpisodicRLEnvironment


class GameEnvironment(EpisodicRLEnvironment):
    def __init__(self):
        super().__init__()
          
    def reset(self) -> GameState:
        self.history: list[GameState] = []
        self.current_state: GameState = GameState()
        self.history.append(self.current_state)
        
        return self.current_state
    
    def step(self, action: GameAction) -> tuple[GameState, GameReward]:
        row, col = self._validate_action(action)
        
        new_board = self.current_state.board.copy()
        new_board[row, col] = action.player_index
        
        next_state = GameState(board=new_board)
        reward = self._get_reward(self.current_state, action, next_state)
        
        self.history.append(next_state)
        self.current_state = next_state
        
        return (next_state, reward)
    
    def _move_in_bounds(self, row: int, col: int, board: np.ndarray) -> bool:
        rows, cols = board.shape
        
        return 0 <= row < rows and 0 <= col < cols

    def _get_reward(self, state: GameState, action: GameAction, next_state: GameState) -> GameReward:
        return GameReward(next_state)

    def _validate_action(self, action: GameAction) -> tuple[int, int]:
        if self.current_state is None:
            raise RuntimeError("Reset the environment before taking an action")
        if self.current_state.is_terminal():
            raise ValueError("Cannot take an action after the game has ended")
        if not isinstance(action, GameAction):
            raise ValueError("Action must be a GameAction")
        if (
            isinstance(action.player_index, (bool, np.bool_))
            or not isinstance(action.player_index, (int, np.integer))
            or action.player_index not in (1, 2)
        ):
            raise ValueError("Player index must be 1 or 2")
        if action.player_index != self.current_state.get_player_index():
            raise ValueError("Action player does not match the current player")
        if not isinstance(action.move, tuple) or len(action.move) != 2:
            raise ValueError("Move must be a pair of integer coordinates")
        
        row, col = action.move
        
        if any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            for value in (row, col)
        ):
            raise ValueError("Move coordinates must be integers")

        if not self._move_in_bounds(row, col, self.current_state.board):
            raise ValueError("Move is out of bounds")

        if self.current_state.board[row, col] != 0:
            raise ValueError("Move targets an occupied cell")
        
        return row, col
