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

Each browser tab owns its game in memory. Refreshing starts a new game; tabs
are independent, and restarting the server does not clear an open tab's game.
The frontend handles turns, move validation, history, wins, and draws. Human
moves and resets need no API calls. Select **Random**, **Actor Critic**, or
**TD Action Value** for either player to request computer moves, one stone at a
time (including two-stone turns). Trained models require their configured board
size; their options are disabled when the current game uses a different size.
Changing the board-size selector starts a new game immediately.

The frontend is plain HTML, CSS, and JavaScript in `src/display/static/`.
`game.js` owns the browser's game rules; `app.js` renders the game and requests
AI suggestions. It fetches the method catalog from `GET /api/methods` to populate
the player selectors, including method names, move routes, and supported sizes.

The application routes are `GET /` for the UI, `GET /api/methods` for discovery,
and `POST /api/move/{method_id}` for stateless move suggestions. The built-in
`random` method works on all supported sizes. `/static/` serves frontend assets.
There are no state/reset endpoints or server-owned games.

Example request to `/api/move/random`:

```json
{"board": [[1, -1], [0, -1]], "current_player": 1, "stones_left": 2}
```

Response: `{"action": 2}`. Actions are zero-based flat indices: `row * size + col`.
The board is square, size 1–19, with 0 empty, 1 Black, and -1 White.
`current_player` is 1 or -1; `stones_left` is 1 or 2. A full board returns
`{"action": null}`. Invalid request structure returns 422.

The backend validates the payload shape and never applies the suggested move.
Random chooses an empty intersection. Trained models use the Python game state
and return `null` for terminal positions; they reject unsupported board sizes
with 422. The frontend checks and applies suggestions using the same rules as
human moves. Requests are trusted to describe the current turn accurately.
Python environments used for training and terminal play keep their own rules.

### Configuring web players

The server loads every `.yaml` or `.yml` file in `configs/routes/` at startup.
For example:

```yaml
id: actor_critic
name: Actor Critic
run_dir: runs/one_step_actor_critic
mode: policy
board_sizes: [13]
```

This exposes `/api/move/actor_critic` and adds **Actor Critic** to both player
selectors. `mode` is `policy` or `action_value`; `run_dir` is relative to the
repository root, or an absolute path. Weights load from `<run_dir>/parameters`.
The current model architecture uses `BOARD_SIZE` from `src/game/constants.py`.
Each route's `board_sizes` must contain exactly that size, and its checkpoint
must have matching dimensions. Human and Random support sizes 1–19 independently
of the training board size.

Add another file with a unique `id` and restart the server to expose another
trained run. No frontend edits are needed. `human` and `random` are reserved
built-in IDs. Invalid configs, missing checkpoints, and incompatible or
nonfinite weights stop startup with the config filename in the error.

Models are cached at startup separately for Black and White. Browser values
`1`/`-1` are converted to training values `1`/`2` during inference. Training does
not change the server's cached weights; restart to load a newer checkpoint.

Run the API tests with `uv run pytest`. Run the frontend rules tests with
`node --test tests/display/test_game.mjs` (Node.js 22.7+).

### Terminal interface

```bash
uv run python src/connect6.py
```

This starts a game where you play Black (`X`) against a simple heuristic bot playing White (`O`).

### Training

Run the training script as a module from the repository root so that Python
can resolve the project's `src.` imports:

```bash
uv run python -m scripts.train configs/train/one_step_actor_critic.yaml
```

Use `configs/train/one_step_td_action_value.yaml` for epsilon-greedy action-value
training. Each config contains `save_path`, `num_episodes`, and `mode` (`policy`
or `action_value`). `policy_kwargs` and `optimization_kwargs` are forwarded to
the selected policy and optimizer constructors, overriding the existing defaults.
Unknown constructor arguments raise an error. The actor-critic policy currently
has no additional constructor options; its learning rates belong in
`optimization_kwargs`.

`value_function_kwargs` and `q_function_kwargs` can also forward constructor
options to the corresponding component; both are empty with the current models.
Player indices and component dependencies are supplied by the agent.

Paths are relative to the working directory. By default, training loads existing
parameters from `<save_path>/parameters` when available and saves results there.
The trainer always uses that parameter directory; `weights_path` is not a config
option. Use a new `save_path` to start a fresh run.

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
from src.display.connect6 import Connect6, play_game, evaluate, random_agent, heuristic_agent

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
