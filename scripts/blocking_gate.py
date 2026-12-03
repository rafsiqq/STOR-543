# builtin
import argparse

# external
import numpy as np
import torch

# internal
from src.game.agent.tactical import TacticalAgent, blockers_needed, stones_left_in_turn
from src.game.models.construction import build_checkpoint_model
from src.game.train.foresight_data import CELLS, SIZE, WINDOWS, has_six, mover, observe


def network(path: str):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_checkpoint_model(saved.get("model_spec") or saved["metadata"]["model_spec"], algorithm="ppo")
    model.load_state_dict(saved["model"] if "model" in saved else saved["learner"]["model"])
    model.eval()

    def choose(board, player, stones_left):
        cells = board.reshape(-1)
        with torch.no_grad():
            logits = model(torch.from_numpy(observe(cells, player).astype(np.float32))[None]).policy_logits[0]
        return int(logits.masked_fill(torch.from_numpy(cells != 0), -torch.inf).argmax())
    return choose


def threats(cells, attacker):
    return WINDOWS[((cells == attacker)[WINDOWS].sum(1) >= 4) & (((cells != 0) & (cells != attacker))[WINDOWS].sum(1) == 0)]


def clutter_test(choose, rng, trials=100):
    results = {}
    for label, cap in (("open", False), ("capped", True)):
        for extra in (0, 6, 14):
            blocked = done = 0
            while done < trials:
                cells = np.zeros(CELLS); board = cells.reshape(SIZE, SIZE)
                d_row, d_col = ((0, 1), (1, 0), (1, 1), (1, -1))[done % 4]
                row, col = rng.integers(SIZE), rng.integers(SIZE)
                line = [(row + k * d_row, col + k * d_col) for k in range(-1, 7)]
                if not all(0 <= r < SIZE and 0 <= c < SIZE for r, c in line):
                    continue
                for r, c in line[2:6]:
                    board[r, c] = 2
                if cap:
                    board[line[1]] = 1
                keep = {r * SIZE + c for r, c in line}
                free = [cell for cell in np.flatnonzero(cells == 0) if cell not in keep]
                picks = rng.choice(free, 3 - cap + 2 * extra, replace=False)
                cells[picks[:3 - cap + extra]] = 1
                cells[picks[3 - cap + extra:]] = 2
                if len(threats(cells, 1)) or len(threats(cells, 2)) > (1 if cap else 3):
                    continue
                for left in (2, 1):
                    cells[choose(board, 1, left)] = 1
                done += 1
                blocked += len(threats(cells, 2)) == 0
            results[f"{label}+{2 * extra}"] = blocked
    return results


def games(choose, opponent_options, count, rng):
    tally = {"win": 0, "draw": 0, "missed_block": 0, "double_threat": 0}
    for index in range(count):
        opponent = TacticalAgent(generator=torch.Generator().manual_seed(index), **opponent_options).choose
        seat = 1 + index % 2
        cells = np.zeros(CELLS); board = cells.reshape(SIZE, SIZE)
        stones, needed, verdict = 0, 0, "draw"
        while stones < CELLS:
            player = mover(stones)
            left = stones_left_in_turn(stones)
            if player == seat and left == 2:
                needed = blockers_needed(threats(cells, 3 - seat), cells == 0)
            if stones < 4:
                cell = rng.choice(np.flatnonzero(cells == 0))
            else:
                cell = (choose if player == seat else opponent)(board, player, left)
            cells[cell] = player
            stones += 1
            if has_six(cells, player):
                verdict = "win" if player == seat else "double_threat" if needed > 2 else "missed_block"
                break
        tally[verdict] += 1
    return tally


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Test whether PPO checkpoints block fours on cluttered boards and how they lose")
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--games", type=int, default=40)
    args = parser.parse_args(argv)
    for path in args.checkpoints:
        choose = network(path)
        print(path)
        print("  fours blocked per 100 (shape+extra stones):", clutter_test(choose, np.random.default_rng(0)))
        print(f"  {args.games} games vs tactical:          ", games(choose, {}, args.games, np.random.default_rng(1)))
        print(f"  {args.games} games vs foresight tactical:", games(choose, {"foresight": True}, args.games, np.random.default_rng(2)), flush=True)


if __name__ == "__main__":
    main()
