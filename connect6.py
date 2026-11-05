"""
Connect6: a playable game + RL-friendly environment.

Rules
-----
* Two players, Black (1) and White (-1), on a size x size board (default 19x19).
* Black places ONE stone on the first turn.
* After that, each player places TWO stones per turn.
* First to get 6 or more in a row (horizontal, vertical, or diagonal) wins.
  This is checked after every single stone, so a win mid-turn ends the game.
* Board full with no winner -> draw.

Design choice for RL
--------------------
Each *stone placement* is one environment step (one "ply"), not each double-move.
So the action space is simply size*size (a flat board index), and the player to
move stays the same for two consecutive steps. This keeps policy heads / bandit
arms / MCTS trees simple. The observation tells you whether you are placing the
first or second stone of your turn.

Usage
-----
    python connect6.py                          # human (Black) vs heuristic (White)
    python connect6.py --black human --white human
    python connect6.py --black random --white heuristic --games 100 --quiet

Moves are typed like "K10" (column letter, row number) or "9 9" (row col, 1-indexed).
Type "q" to quit.

Dependencies: numpy
"""

from __future__ import annotations

import argparse
import random
from typing import Callable, Optional

import numpy as np

BLACK, WHITE, EMPTY = 1, -1, 0
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
COL_LETTERS = "ABCDEFGHJKLMNOPQRST"  # skips "I", Go-style; supports up to 19 columns


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
class Connect6:
    """Connect6 environment. One step = one stone placement."""

    def __init__(self, size: int = 19, win_length: int = 6):
        if size > len(COL_LETTERS):
            raise ValueError(f"size must be <= {len(COL_LETTERS)} for text display")
        self.size = size
        self.win_length = win_length
        self.reset()

    # ---- core API ---------------------------------------------------------- #
    def reset(self) -> np.ndarray:
        self.board = np.zeros((self.size, self.size), dtype=np.int8)
        self.current_player = BLACK
        self.stones_left = 1          # stones the current player still has to place this turn
        self.move_count = 0           # total stones placed
        self.winner: Optional[int] = None  # BLACK / WHITE / 0 (draw) / None (ongoing)
        self.done = False
        self.last_move: Optional[tuple[int, int]] = None
        self.history: list[tuple[int, int, int]] = []  # (player, row, col)
        return self.get_observation()

    def step(self, action: int):
        """
        Place a stone at flat index `action` for the current player.

        Returns (obs, reward, done, info). Reward is from the perspective of the
        player who just moved: +1 if that move won the game, else 0 (draws are 0).
        info["player"] is who moved; info["winner"] is set when done.
        """
        if self.done:
            raise RuntimeError("Game is over; call reset().")
        r, c = divmod(int(action), self.size)
        if not (0 <= r < self.size and 0 <= c < self.size) or self.board[r, c] != EMPTY:
            raise ValueError(f"Illegal move: {self.action_to_str(action)}")

        mover = self.current_player
        self.board[r, c] = mover
        self.last_move = (r, c)
        self.history.append((mover, r, c))
        self.move_count += 1
        self.stones_left -= 1

        reward = 0.0
        if self._makes_line(r, c, mover):
            self.winner, self.done, reward = mover, True, 1.0
        elif self.move_count == self.size * self.size:
            self.winner, self.done = 0, True  # draw
        elif self.stones_left == 0:
            self.current_player = -mover
            self.stones_left = 2

        info = {"player": mover, "winner": self.winner}
        return self.get_observation(), reward, self.done, info

    # ---- queries ----------------------------------------------------------- #
    def legal_actions(self) -> np.ndarray:
        return np.flatnonzero(self.board.ravel() == EMPTY)

    def legal_mask(self) -> np.ndarray:
        return (self.board.ravel() == EMPTY)

    def would_win(self, action: int, player: Optional[int] = None) -> bool:
        """Would `player` (default: current) win by placing a stone at `action`?"""
        player = self.current_player if player is None else player
        r, c = divmod(int(action), self.size)
        if self.board[r, c] != EMPTY:
            return False
        self.board[r, c] = player
        try:
            return self._makes_line(r, c, player)
        finally:
            self.board[r, c] = EMPTY

    def get_observation(self) -> np.ndarray:
        """
        Float32 array of shape (4, size, size), from the CURRENT player's view:
          0: my stones
          1: opponent stones
          2: last stone placed (one-hot)
          3: all ones if I'm placing the 2nd stone of my turn, else all zeros
        """
        me, opp = self.current_player, -self.current_player
        obs = np.zeros((4, self.size, self.size), dtype=np.float32)
        obs[0] = self.board == me
        obs[1] = self.board == opp
        if self.last_move is not None:
            obs[2][self.last_move] = 1.0
        if self.stones_left == 1 and self.move_count > 1:
            obs[3] = 1.0
        return obs

    def copy(self) -> "Connect6":
        """Cheap clone, handy for MCTS / rollouts."""
        g = Connect6.__new__(Connect6)
        g.size, g.win_length = self.size, self.win_length
        g.board = self.board.copy()
        g.current_player = self.current_player
        g.stones_left = self.stones_left
        g.move_count = self.move_count
        g.winner = self.winner
        g.done = self.done
        g.last_move = self.last_move
        g.history = list(self.history)
        return g

    # ---- helpers ----------------------------------------------------------- #
    def _makes_line(self, r: int, c: int, player: int) -> bool:
        """Does the stone at (r, c) (already on the board) complete >= win_length in a row?"""
        b, n = self.board, self.size
        for dr, dc in DIRECTIONS:
            count = 1
            for sign in (1, -1):
                rr, cc = r + sign * dr, c + sign * dc
                while 0 <= rr < n and 0 <= cc < n and b[rr, cc] == player:
                    count += 1
                    rr += sign * dr
                    cc += sign * dc
            if count >= self.win_length:
                return True
        return False

    def action_to_str(self, action: int) -> str:
        r, c = divmod(int(action), self.size)
        return f"{COL_LETTERS[c]}{r + 1}"

    def parse_action(self, text: str) -> int:
        """Parse 'K10' or '9 9' (row col) into a flat action index. Raises ValueError."""
        t = text.strip().upper().replace(",", " ")
        parts = t.split()
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            r, c = int(parts[0]) - 1, int(parts[1]) - 1
        elif len(t) >= 2 and t[0] in COL_LETTERS and t[1:].isdigit():
            c, r = COL_LETTERS.index(t[0]), int(t[1:]) - 1
        else:
            raise ValueError("Use a move like 'K10' or '9 9'.")
        if not (0 <= r < self.size and 0 <= c < self.size):
            raise ValueError("Off the board.")
        return r * self.size + c

    def render(self) -> str:
        sym = {BLACK: "X", WHITE: "O", EMPTY: "."}
        # Mark every stone from the most recent turn with "*"
        last_turn = set()
        if self.history:
            last_player = self.history[-1][0]
            for p, r, c in reversed(self.history):
                if p != last_player:
                    break
                last_turn.add((r, c))
        header = "    " + " ".join(f"{COL_LETTERS[c]} " for c in range(self.size))
        lines = [header]
        for r in range(self.size):
            row = []
            for c in range(self.size):
                mark = "*" if (r, c) in last_turn else " "
                row.append(sym[int(self.board[r, c])] + mark)
            lines.append(f"{r + 1:>3} " + " ".join(row) + f" {r + 1}")
        lines.append(header)
        return "\n".join(lines)

    def status_line(self) -> str:
        if self.done:
            if self.winner == 0:
                return "Draw!"
            return f"{'Black (X)' if self.winner == BLACK else 'White (O)'} wins!"
        name = "Black (X)" if self.current_player == BLACK else "White (O)"
        if self.move_count == 0:
            return f"{name} to place 1 stone."
        which = "1st" if self.stones_left == 2 else "2nd"
        return f"{name} to place {which} of 2 stones."

    def __str__(self) -> str:
        return self.render()


# --------------------------------------------------------------------------- #
# Agents: anything callable as agent(game) -> flat action index
# --------------------------------------------------------------------------- #
Agent = Callable[[Connect6], int]


def random_agent(game: Connect6) -> int:
    return int(random.choice(game.legal_actions()))


def heuristic_agent(game: Connect6, radius: int = 2) -> int:
    """
    Simple baseline:
      1. If any stone wins immediately, play it.
      2. Else if the opponent could win with one stone, block it.
      3. Else play a random empty cell within `radius` of existing stones
         (center if the board is empty).
    It does NOT understand double-threats (needs 2 stones to complete) - that's
    exactly the kind of thing a learned model should pick up.
    """
    n = game.size
    if game.move_count == 0:
        return (n // 2) * n + n // 2

    ys, xs = np.nonzero(game.board)
    near = np.zeros_like(game.board, dtype=bool)
    for y, x in zip(ys, xs):
        near[max(0, y - radius): y + radius + 1, max(0, x - radius): x + radius + 1] = True
    candidates = np.flatnonzero((near & (game.board == EMPTY)).ravel())
    if len(candidates) == 0:
        candidates = game.legal_actions()

    me, opp = game.current_player, -game.current_player
    for a in candidates:
        if game.would_win(a, me):
            return int(a)
    blocks = [a for a in candidates if game.would_win(a, opp)]
    if blocks:
        return int(random.choice(blocks))
    return int(random.choice(candidates))


def human_agent(game: Connect6) -> int:
    while True:
        text = input("Your move (e.g. K10, or 'q' to quit): ").strip()
        if text.lower() in {"q", "quit", "exit"}:
            raise KeyboardInterrupt
        try:
            a = game.parse_action(text)
            if game.board.ravel()[a] != EMPTY:
                print("That spot is taken.")
                continue
            return a
        except ValueError as e:
            print(e)


AGENTS: dict[str, Agent] = {
    "human": human_agent,
    "random": random_agent,
    "heuristic": heuristic_agent,
}


# --------------------------------------------------------------------------- #
# Playing / evaluating
# --------------------------------------------------------------------------- #
def play_game(black: Agent, white: Agent, size: int = 19, verbose: bool = True) -> int:
    """Play one full game. Returns winner: 1 (Black), -1 (White), 0 (draw)."""
    game = Connect6(size)
    agents = {BLACK: black, WHITE: white}
    if verbose:
        print(game)
    while not game.done:
        if verbose:
            print("\n" + game.status_line())
        player = game.current_player
        action = agents[player](game)
        game.step(action)
        if verbose:
            if agents[player] is not human_agent:
                print(f"  -> {game.action_to_str(action)}")
            print(game)
    if verbose:
        print("\n" + game.status_line())
    return game.winner


def evaluate(agent_a: Agent, agent_b: Agent, n_games: int = 100, size: int = 19) -> dict:
    """
    Head-to-head match, alternating colors each game so neither agent gets a
    fixed seat. Returns win/loss/draw counts from agent_a's perspective, plus
    a per-color breakdown (useful for checking first/second-player bias!).
    """
    res = {"a_wins": 0, "b_wins": 0, "draws": 0, "a_wins_as_black": 0, "a_games_as_black": 0}
    for i in range(n_games):
        a_is_black = i % 2 == 0
        black, white = (agent_a, agent_b) if a_is_black else (agent_b, agent_a)
        w = play_game(black, white, size, verbose=False)
        if a_is_black:
            res["a_games_as_black"] += 1
        if w == 0:
            res["draws"] += 1
        elif (w == BLACK) == a_is_black:
            res["a_wins"] += 1
            res["a_wins_as_black"] += a_is_black
        else:
            res["b_wins"] += 1
    return res


def main():
    p = argparse.ArgumentParser(description="Play Connect6")
    p.add_argument("--black", choices=AGENTS, default="human")
    p.add_argument("--white", choices=AGENTS, default="heuristic")
    p.add_argument("--size", type=int, default=19, help="board size (default 19)")
    p.add_argument("--games", type=int, default=1, help="number of games (>1 runs an evaluation)")
    p.add_argument("--quiet", action="store_true", help="don't print boards")
    args = p.parse_args()

    black, white = AGENTS[args.black], AGENTS[args.white]
    try:
        if args.games > 1:
            print(evaluate(black, white, args.games, args.size))
        else:
            play_game(black, white, args.size, verbose=not args.quiet)
    except KeyboardInterrupt:
        print("\nGame aborted.")


if __name__ == "__main__":
    main()