# builtin
from functools import lru_cache

# external
import numpy as np
import torch

# internal
from src.game.constants import DIRECTIONS, WIN_COUNT
from src.game.elements import GameAction, GameState
from src.rl.agent.agent import Agent
from src.rl.agent.selection import ActMode
from src.rl.experience import Decision


BUILD_WEIGHTS = 8.0 ** np.arange(WIN_COUNT + 1)
DENY_WEIGHTS = BUILD_WEIGHTS / 2


@lru_cache
def winning_windows(size: int) -> np.ndarray:
    windows = [
        [(row + step * d_row) * size + col + step * d_col for step in range(WIN_COUNT)]
        for d_row, d_col in DIRECTIONS
        for row in range(size)
        for col in range(size)
        if 0 <= row + (WIN_COUNT - 1) * d_row < size and 0 <= col + (WIN_COUNT - 1) * d_col < size
    ]
    return np.array(windows, dtype=np.int64).reshape(-1, WIN_COUNT)


def stones_left_in_turn(stones_played: int) -> int:
    return 1 if stones_played == 0 or stones_played % 2 == 0 else 2


def blockers_needed(threats: np.ndarray, empty: np.ndarray) -> int:
    if len(threats) == 0:
        return 0
    open_cells = np.zeros((len(threats), empty.size), dtype=bool)
    np.put_along_axis(open_cells, threats, empty[threats], axis=1)
    if open_cells.all(axis=0).any():
        return 1
    firsts = np.flatnonzero(open_cells[0])
    return 2 if any(open_cells[~open_cells[:, cell]].all(axis=0).any() for cell in firsts) else 3


def forcing_sets(cells: np.ndarray, attacker: int, stones: int) -> list[np.ndarray]:
    windows = winning_windows(int(cells.size ** 0.5))
    own = (cells == attacker)[windows].sum(axis=1)
    live = ((cells != 0) & (cells != attacker))[windows].sum(axis=1) == 0
    near = windows[live & (own >= WIN_COUNT - 3)]
    candidates = np.unique(near[cells[near] == 0])
    if candidates.size == 0:
        return []
    live_windows, live_own = windows[live], own[live]
    member = (live_windows[None] == candidates[:, None, None]).any(axis=-1)
    needed = WIN_COUNT - 2

    def unstoppable(group: tuple[int, ...]) -> bool:
        empty = cells == 0
        empty[candidates[list(group)]] = False
        return blockers_needed(live_windows[live_own + member[list(group)].sum(axis=0) >= needed], empty) > 2

    groups = [(index,) for index in np.flatnonzero((live_own + member >= needed).sum(axis=1) >= 3)]
    if stones > 1:
        counts = (live_own + member[:, None].astype(np.int8) + member[None] >= needed).sum(axis=-1)
        groups += [(int(a), int(b)) for a, b in zip(*np.nonzero(np.triu(counts >= 3, 1)))]
    return [candidates[list(group)] for group in groups if unstoppable(group)]


def tactical_scores(board: np.ndarray, player: int, stones_left: int, *, foresight: bool = False) -> np.ndarray:
    cells = board.reshape(-1)
    windows = winning_windows(board.shape[0])
    mine = (cells == player)[windows].sum(axis=1)
    theirs = ((cells != 0) & (cells != player))[windows].sum(axis=1)

    def covered(selected: np.ndarray, weights: np.ndarray | float = 1.0) -> np.ndarray:
        scores = np.zeros(cells.size)
        np.add.at(scores, windows[selected], np.broadcast_to(weights, (WIN_COUNT, selected.sum())).T)
        return np.where(cells == 0, scores, -np.inf)

    winning = (theirs == 0) & (mine >= WIN_COUNT - stones_left)
    if winning.any():
        return covered(winning, mine[winning])
    threats = (mine == 0) & (theirs >= WIN_COUNT - 2)
    if threats.any():
        blocks = covered(threats)
        if not foresight:
            return blocks
        empty = cells == 0
        sound = [
            cell for cell in np.flatnonzero(blocks > 0)
            if blockers_needed(windows[threats & (windows != cell).all(axis=1)], empty) < stones_left
        ]
        if sound:
            blocks[np.setdiff1d(np.flatnonzero(empty), sound)] = 0
        return blocks
    build, deny = theirs == 0, (mine == 0) & (theirs > 0)
    scores = covered(build, BUILD_WEIGHTS[mine[build]])
    if deny.any():
        scores = scores + covered(deny, DENY_WEIGHTS[theirs[deny]])
    if not foresight:
        return scores

    def among(chosen: np.ndarray, values: np.ndarray | float = 0.0) -> np.ndarray:
        ranked = np.where(cells == 0, -1.0, -np.inf)
        ranked[chosen] = values + scores[chosen] / (2 * scores[chosen].max() + 1)
        return ranked

    attacks = forcing_sets(cells, player, stones_left)
    if attacks:
        return among(np.unique(np.concatenate(attacks)))
    opponent = int(cells[(cells != 0) & (cells != player)][0]) if theirs.any() else 0
    dangers = forcing_sets(cells, opponent, 2) if opponent else []
    if not dangers:
        return scores
    defences = np.flatnonzero((cells == 0) & (covered((mine == 0) & (theirs >= WIN_COUNT - 3)) > 0))
    remaining, trial = [], cells.copy()
    for cell in defences:
        trial[cell] = player
        remaining.append(len(forcing_sets(trial, opponent, 2)))
        trial[cell] = 0
    return among(defences, -np.array(remaining, dtype=float))


class TacticalAgent(Agent):
    def __init__(self, *, mistake_rate: float = 0.0, foresight: bool = False,
                 generator: torch.Generator | None = None):
        if isinstance(mistake_rate, bool) or not 0.0 <= mistake_rate <= 1.0:
            raise ValueError("mistake_rate must lie between 0 and 1")
        self.mistake_rate = mistake_rate
        self.foresight = foresight
        self.generator = generator

    def act(self, state: GameState, *, mode: ActMode = "collect") -> Decision:
        if state.is_terminal():
            raise ValueError("Cannot act on a terminal state")
        return Decision(GameAction.from_flattened_index(
            state.get_player_index(),
            self.choose(state.board, state.get_player_index(), stones_left_in_turn(int((state.board != 0).sum()))),
        ))

    def choose(self, board: np.ndarray, player: int, stones_left: int) -> int:
        legal = np.flatnonzero(board.reshape(-1) == 0)
        if legal.size == 0:
            raise ValueError("No legal actions available")
        if self.mistake_rate and self._uniform() < self.mistake_rate:
            return int(legal[self._index(legal.size)])
        scores = tactical_scores(board, player, stones_left, foresight=self.foresight)
        best = np.flatnonzero(scores == scores.max())
        return int(best[self._index(best.size)])

    def _uniform(self) -> float:
        return float(torch.rand((), generator=self.generator, device=self._device()).item())

    def _index(self, upper: int) -> int:
        return int(torch.randint(upper, (1,), generator=self.generator, device=self._device()).item())

    def _device(self) -> torch.device | str:
        return self.generator.device if self.generator is not None else "cpu"
