# builtin

# external

# internal
from game.constants import BOARD_SIZE
from rl.elements.action import Action



class PlayerMove(Action):
    player_index: int
    move: tuple[int, int]
    
    def flattened_index(self) -> int:
        row, col = self.move
        
        return row * BOARD_SIZE + col