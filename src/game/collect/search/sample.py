# builtin
from dataclasses import dataclass

# external

# internal
from src.game.elements import GameAction, GameState


@dataclass(frozen=True)
class GameSearchSample:
    state: GameState
    policy_target: dict[GameAction, float]
    outcome: float
    player_index: int
    decision_index: int
