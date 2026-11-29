# builtin

# external
import numpy as np

# internal
from src.game.constants import BOARD_SIZE, DIRECTIONS, WIN_COUNT
from src.game.elements.action import GameAction
from src.rl.elements.state import State


class GameState(State[tuple[np.ndarray, np.ndarray, np.ndarray]]):
    def __init__(self, board: np.ndarray | None = None):
        if board is None:
            board = np.zeros((BOARD_SIZE, BOARD_SIZE))
        self._board = np.frombuffer(board.tobytes(), dtype=board.dtype).reshape(board.shape)

        super().__init__()
        
        self._calculate_player_index()
        self._check_if_won()
         
    @property
    def board(self) -> np.ndarray:
        return self._board

    def get_state_key(self) -> str:
        shape = "x".join(str(size) for size in self.board.shape)
        return f"{shape}:{self.board.astype(np.uint8).tobytes().hex()}"

    def _check_if_won(self):
        self._terminal = False
        self._win_index: int | None = None

        size = self.board.shape[0]
        for row in range(size):
            for col in range(size):
                player = int(self.board[row, col])
                if player == 0:
                    continue

                for d_row, d_col in DIRECTIONS:
                    if not self._is_start_of_run(row, col, d_row, d_col, player):
                        continue

                    count = self._count_direction(row, col, d_row, d_col)
                    if count >= WIN_COUNT:
                        self._terminal = True
                        self._win_index = player
                        return

        if not (self.board == 0).any():
            self._terminal = True
            self._win_index = None

    def _in_bounds(self, row: int, col: int) -> bool:
        size = self.board.shape[0]
        return 0 <= row < size and 0 <= col < size

    def _count_direction(self, row: int, col: int, d_row: int, d_col: int) -> int:
        player = int(self.board[row, col])
        if player == 0:
            return 0
        count = 1
        current_row = row + d_row
        current_col = col + d_col
        while self._in_bounds(current_row, current_col) and int(self.board[current_row, current_col]) == player:
            count += 1
            current_row += d_row
            current_col += d_col
        return count

    def _is_start_of_run(self, row: int, col: int, d_row: int, d_col: int, player: int) -> bool:
        back_row = row - d_row
        back_col = col - d_col
        return not (self._in_bounds(back_row, back_col) and int(self.board[back_row, back_col]) == player)
    
    def _calculate_player_index(self):
        stones = int(np.count_nonzero(self.board))
        self._player_index = 1 if stones == 0 or ((stones - 1) // 2) % 2 else 2
            
    def get_valid_actions(self) -> list[GameAction]:
        if self.is_terminal():
            return []
        
        empty_positions = np.argwhere(self.board == 0)
        player_id = self.get_player_index()
        
        return [GameAction(player_id, (int(row), int(col))) for row, col in empty_positions]
    
    def get_legal_action_mask(self) -> np.ndarray:
        mask = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=np.bool_)
        if not self.is_terminal():
            rows, cols = np.nonzero(self.board == 0)
            mask[rows * BOARD_SIZE + cols] = True
        return mask

    def _set_state_representation(self):
        if self.board is None:
            raise RuntimeError("Tried to use GameState.board, but was None")
        
        flattened = self.board.flatten()
        
        player_1_pieces = np.where(flattened == 1, 1.0, 0.0).astype(dtype=np.float32)
        player_2_pieces = np.where(flattened == 2, 1.0, 0.0).astype(dtype=np.float32)
        
        total_cells = float(self.board.size)
        empty_fraction = float(np.sum(flattened == 0)) / total_cells
        empty = np.array([empty_fraction], dtype=np.float32)

        self._representation = tuple(
            np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
            for value in (empty, player_1_pieces, player_2_pieces)
        )
        
    
    def get_win_index(self) -> int | None:
        return self._win_index
    
    def get_player_index(self) -> int:
        if self._player_index is None:
            raise RuntimeError("Tried to access GameState._player_index prior to initalization")
        
        return self._player_index
