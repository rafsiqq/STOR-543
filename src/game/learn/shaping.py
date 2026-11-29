# builtin
from dataclasses import replace
from math import isfinite, tanh

# external
import numpy as np

# internal
from src.game.agent.tactical import winning_windows
from src.game.collect import GameTransition
from src.game.constants import WIN_COUNT
from src.game.elements import GameState
from src.game.learn.encoding import GameTransitionEncoder
from src.game.models import GameObservationEncoder
from src.rl.experience import LearningTransition


LINE_WEIGHTS = np.concatenate(([0.0], 4.0 ** np.arange(1, WIN_COUNT + 1) / 4.0 ** (WIN_COUNT - 1)))


def line_strength(board: np.ndarray, player: int) -> float:
    cells = board.reshape(-1)[winning_windows(board.shape[0])]
    mine = (cells == player).sum(axis=1)
    unopposed = ((cells != 0) & (cells != player)).sum(axis=1) == 0
    return float(LINE_WEIGHTS[mine[unopposed]].sum())


def position_potential(state: GameState, player: int, scale: float) -> float:
    if state.is_terminal():
        return 0.0
    return scale * tanh(line_strength(state.board, player) - line_strength(state.board, 3 - player))


class ShapedTransitionEncoder(GameTransitionEncoder):
    def __init__(self, *, scale: float, discount: float, encoder: GameObservationEncoder | None = None):
        super().__init__(encoder)
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not isfinite(scale) or scale <= 0:
            raise ValueError("Shaping scale must be a finite positive number")
        self.scale = float(scale)
        self.discount = discount

    def encode(self, transition: GameTransition, **options) -> LearningTransition:
        player = transition.player_index
        shaping = (
            self.discount ** transition.decision_steps * position_potential(transition.next_state, player, self.scale)
            - position_potential(transition.state, player, self.scale)
        )
        return super().encode(replace(transition, reward=transition.reward + shaping), **options)
