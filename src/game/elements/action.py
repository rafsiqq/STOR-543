# builtin
from dataclasses import dataclass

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
