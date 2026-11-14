# builtin
from dataclasses import dataclass

# external

# internal
from src.game.elements import GameState
from src.rl.experience import Decision


@dataclass(frozen=True)
class GameTransition:
    state: GameState
    decision: Decision
    reward: float
    next_state: GameState
    player_index: int
    terminated: bool
    truncated: bool
    environment_steps: int
    decision_index: int
    next_decision: Decision | None = None
    decision_steps: int = 1
