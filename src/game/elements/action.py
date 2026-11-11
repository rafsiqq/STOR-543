# builtin
from dataclasses import dataclass
from numbers import Integral

# external

# internal
from src.game.constants import BOARD_SIZE
from src.rl.elements.action import Action



@dataclass(frozen=True)
class GameAction(Action):
    player_index: int
    move: tuple[int, int]
    
    def flattened_index(self) -> int:
        row, col = self.move
        
        return row * BOARD_SIZE + col

    @classmethod
    def from_flattened_index(cls, player_index: int, index: int) -> "GameAction":
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise ValueError("Action index must be an integer")
        if not 0 <= index < BOARD_SIZE * BOARD_SIZE:
            raise ValueError("Action index is out of bounds")
        return cls(player_index, divmod(int(index), BOARD_SIZE))
