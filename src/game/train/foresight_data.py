# builtin
from multiprocessing import Pool
from pathlib import Path

# external
import numpy as np
import torch

# internal
from src.game.agent.tactical import stones_left_in_turn, tactical_scores, winning_windows
from src.game.constants import BOARD_SIZE, POLICY_OUT_DIM, WIN_COUNT


SIZE = BOARD_SIZE
CELLS = POLICY_OUT_DIM
WINDOWS = winning_windows(SIZE)
SHAPE_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
URGENT_WEIGHT = 4.0


def mover(stones: int) -> int:
    return 1 if stones == 0 or ((stones - 1) // 2) % 2 == 1 else 2


def observe(cells: np.ndarray, player: int) -> np.ndarray:
    follows = 1 if (np.count_nonzero(cells) // 2) % 2 else 2
    return np.concatenate((cells == player, cells == 3 - player, [follows == player, follows != player]))


def has_six(cells: np.ndarray, player: int) -> bool:
    return bool(((cells == player)[WINDOWS].sum(axis=1) == WIN_COUNT).any())


def live_fours(cells: np.ndarray, player: int) -> bool:
    own = (cells == player)[WINDOWS].sum(axis=1)
    other = ((cells != 0) & (cells != player))[WINDOWS].sum(axis=1)
    return bool(((own >= WIN_COUNT - 2) & (other == 0)).any())


def planted_shape(rng: np.random.Generator) -> list[int]:
    while True:
        d_row, d_col = SHAPE_DIRECTIONS[rng.integers(4)]
        row, col = rng.integers(SIZE), rng.integers(SIZE)
        line = [(row + step * d_row, col + step * d_col) for step in range(6)]
        if all(0 <= r < SIZE and 0 <= c < SIZE for r, c in line):
            keep = rng.choice(6, size=rng.integers(3, 6), replace=False)
            return [line[index][0] * SIZE + line[index][1] for index in keep]


def play_game(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cells = np.zeros(CELLS)
    board = cells.reshape(SIZE, SIZE)
    opening = int(rng.integers(0, 5)) if rng.random() < 0.3 else int(rng.integers(5, 61))
    noise = rng.random() * 0.3
    shapes = {int(rng.integers(1, 3)): planted_shape(rng)} if rng.random() < 0.6 else {}
    if rng.random() < 0.3 and shapes:
        shapes[3 - next(iter(shapes))] = planted_shape(rng)
    observations, targets, weights, players = [], [], [], []
    stones, winner = 0, 0
    while stones < CELLS:
        player = mover(stones)
        empty = np.flatnonzero(cells == 0)
        if stones < opening:
            wanted = [cell for cell in shapes.get(player, []) if cells[cell] == 0]
            cell = wanted[0] if wanted else rng.choice(empty)
            cells[cell] = player
            if has_six(cells, player):
                cells[cell] = 0
                opening = stones
                continue
        else:
            scores = tactical_scores(board, player, stones_left_in_turn(stones), foresight=True)
            best = scores == scores.max()
            urgent = live_fours(cells, 3 - player) or live_fours(cells, player)
            observations.append(observe(cells, player))
            targets.append(best)
            weights.append(URGENT_WEIGHT if urgent else 1.0)
            players.append(player)
            cell = rng.choice(empty) if rng.random() < noise else rng.choice(np.flatnonzero(best))
            cells[cell] = player
        stones += 1
        if has_six(cells, player):
            winner = player
            break
    outcomes = [0.0 if winner == 0 else 1.0 if winner == player else -1.0 for player in players]
    return (np.array(observations, dtype=bool).reshape(-1, 2 * CELLS + 2), np.array(targets, dtype=bool).reshape(-1, CELLS),
            np.array(weights, dtype=np.float32), np.array(outcomes, dtype=np.float32))


def write_shard(job: tuple[Path, int, int]) -> int:
    path, first_seed, games = job
    if path.exists():
        return torch.load(path)["weights"].shape[0]
    parts = [play_game(first_seed + index) for index in range(games)]
    shard = {name: torch.from_numpy(np.concatenate([part[index] for part in parts]))
             for index, name in enumerate(("observations", "targets", "weights", "outcomes"))}
    temporary = path.with_suffix(".tmp")
    torch.save(shard, temporary)
    temporary.replace(path)
    return shard["weights"].shape[0]


def generate(directory: Path, shards: int, games_per_shard: int, workers: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    jobs = [(directory / f"shard_{index:03d}.pt", 1_000_000 * (index + 1), games_per_shard) for index in range(shards)]
    with Pool(workers) as pool:
        for done, count in enumerate(pool.imap_unordered(write_shard, jobs), start=1):
            print(f"shard {done}/{shards} positions={count}", flush=True)

