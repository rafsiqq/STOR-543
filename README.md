# Connect6

A playable Connect6 game in Python, built as a testbed for experimenting with RL / bandit / search methods.

## Quick start

**Requirements:** [uv](https://docs.astral.sh/uv/).

### Browser interface

From the repository root:

```bash
uv sync
uv run uvicorn src.display.server:app --reload
```

Open [localhost:8000](http://localhost:8000). Click intersections to play as
Black and White on the same board. Black opens with one stone; subsequent turns
use two stones. Choose a board size and click **New game** to restart.

This is a local app with one shared game in memory. Refreshing the page loads
the current game; restarting the server (including an automatic reload) clears
it. Run a single server worker. Multiple tabs share the same game; refresh a tab
to see moves made elsewhere.

The frontend is plain HTML, CSS, and JavaScript in `src/display/static/`. `METHODS` at
the top of `app.js` holds each method's name, input type, and move route. Only
human input is wired up for now; computer endpoints and agent adapters will be
added separately.

The three API routes are:

| Route | Request JSON | Behavior |
|---|---|---|
| `GET /api/state` | — | Return the current game |
| `POST /api/reset` | `{"size": 19}` (or `{}` for default size) | Replace the game; sizes 1–19 |
| `POST /api/move` | `{"action": 180}` | Place one stone for the current player |

Actions are zero-based flat indices: `row * size + col`. All three routes return
the same state fields: `size`, `win_length`, `board` (0 empty, 1 Black, -1 White),
`current_player`, `stones_left`, `move_count`, `done`, `winner` (null ongoing,
0 draw, 1 Black, -1 White), `last_move` (`[row, col]` or null), `history`
(`[player, row, col]` entries), and `status`.

Invalid or occupied actions return 400, moves after game over return 409, and
invalid request fields return 422. Rejected requests leave the game unchanged.
Interactive API documentation is available at [localhost:8000/docs](http://localhost:8000/docs).

Run the API tests with `uv run pytest`.

### Terminal interface

```bash
uv run python src/connect6.py
```

This starts a game where you play Black (`X`) against a simple heuristic bot playing White (`O`).

## The rules

Connect6 is a tic-tac-toe variant played on a grid (19×19 by default).

1. **Black moves first and places just 1 stone.**
2. After that, **each player places 2 stones per turn**, alternating turns.
3. **The first player to get 6 or more stones in a row wins.** Rows can be horizontal, vertical, or diagonal. Lines longer than 6 also count.
4. A win counts **immediately**. If your first stone of a turn completes six in a row, the game ends right there.
5. If the board fills up with no winner, the game is a draw.

The 1-then-2 structure exists to offset the usual advantage of moving first.

## Making a move

The board is displayed with letters across the top and numbers down the side:

```
    A  B  C  D  E  F  G  H  J
  1 .  .  .  .  .  .  .  .  .  1
  2 .  .  .  .  .  .  .  .  .  2
  3 .  .  .  .  .  .  .  .  .  3
  4 .  .  .  .  X  .  .  .  .  4
  5 .  .  .  .  .  O* .  .  .  5
  ...
```

- `X` = Black, `O` = White, `.` = empty
- A `*` marks the stones placed in the most recent turn
- Column letters skip `I` (as in Go): `A B C D E F G H J K L M N O P Q R S T`
- Row 1 is at the top

When prompted, type a move in either format:

| Format | Example | Meaning |
|---|---|---|
| Letter + number | `K10` | column K, row 10 |
| Row + column (1-indexed) | `10 9` | row 10, column 9 |

Case doesn't matter. On your turn you'll be prompted **twice** (except for Black's very first move), and the status line tells you which stone you're placing, e.g. `Black (X) to place 2nd of 2 stones.`

Type `q` at any prompt to quit. Invalid or occupied spots just re-prompt you.

## Game options

```bash
python connect6.py --black human --white human       # two humans, same terminal
python connect6.py --black heuristic --white human   # you play White
python connect6.py --size 13                         # smaller board (any size up to 19)
```

| Flag | Choices | Default | Description |
|---|---|---|---|
| `--black` | `human`, `random`, `heuristic` | `human` | Who plays Black |
| `--white` | `human`, `random`, `heuristic` | `heuristic` | Who plays White |
| `--size` | 1 to 19 | `19` | Board size |
| `--games` | any integer | `1` | If > 1, runs a head-to-head evaluation instead of a single game |
| `--quiet` | (flag) | off | Don't print boards |

Smaller boards (e.g. `--size 13`) make for quicker games.

### The built-in opponents

- **`random`**: plays uniformly random legal moves.
- **`heuristic`**: takes an immediate win if it has one, blocks a single-stone win by you, and otherwise plays near existing stones. It does **not** understand double threats, so it's beatable.

## Playing against your own AI / running experiments

Agents are just functions: `agent(game) -> action`, where `action` is a flat board index (`row * size + col`).

```python
from connect6 import Connect6, play_game, evaluate, random_agent, heuristic_agent

# Watch one game
play_game(heuristic_agent, random_agent, size=15)

# Compare two agents over 100 games (colors alternate automatically)
print(evaluate(heuristic_agent, random_agent, n_games=100, size=15))
```

Using the environment directly (one step = one stone):

```python
game = Connect6(size=15)
obs = game.reset()                    # shape (4, 15, 15)
while not game.done:
    action = my_agent(game)
    obs, reward, done, info = game.step(action)
```

Useful methods: `legal_actions()`, `legal_mask()`, `would_win(action)`, `copy()` (for MCTS rollouts), and `get_observation()`.

The observation planes, from the current player's perspective, are: your stones, opponent stones, the last move, and a flag set when you're placing the second stone of your turn.
