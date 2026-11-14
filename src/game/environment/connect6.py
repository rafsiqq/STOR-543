# builtin

# external

# internal
from src.game.elements import GameState
from src.game.environment.simulator import GameSimulator
from src.rl.environment import EpisodicRLEnvironment


class GameEnvironment(EpisodicRLEnvironment):
    def __init__(self):
        super().__init__(GameSimulator())

    def reset(self) -> GameState:
        self.current_state = GameState()
        self.truncated = False
        return self.current_state
