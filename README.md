# Connect6

A playable Connect6 game in Python, built as a testbed for experimenting with RL / bandit / search methods.

## Quick start

**Requirements:** [uv](https://docs.astral.sh/uv/).

### PyTorch builds

The default uv environment installs CPU PyTorch, including on Linux:

```bash
uv sync --locked
uv run --locked python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

For an NVIDIA compute node using the CUDA 13.0 build, disable the default `cpu`
dependency group and enable the `cu130` extra:

```bash
uv sync --locked --no-group cpu --extra cu130
uv run --locked --no-group cpu --extra cu130 python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
uv run --locked --no-group cpu --extra cu130 python -m scripts.train configs/train/one_step_actor_critic.yaml
```

Keep these flags on subsequent `uv run` commands in the GPU environment. A plain
`uv sync` or `uv run` selects the CPU group again. The CPU group and CUDA extra
are mutually exclusive. `--no-dev` can additionally omit development dependencies;
`--no-default-groups` also omits CPU PyTorch unless another backend is selected.

CUDA wheels require Linux or Windows, a compatible NVIDIA GPU, and an NVIDIA
driver supporting CUDA 13.0. Check GPU availability on an allocated compute node;
login nodes may not expose a GPU. Selecting the CUDA build installs the numerical
backend; set `device: cuda` in the training YAML to move models and observations to the GPU.

Backend selection uses uv's [PyTorch index configuration](https://docs.astral.sh/uv/guides/integration/pytorch/).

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
**SARSA** for either player to request computer moves, one stone at a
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
The board is square, size 1â€“19, with 0 empty, 1 Black, and -1 White.
`current_player` is 1 or -1; `stones_left` is 1 or 2. A full board returns
`{"action": null}`. Invalid request structure returns 422.

The backend validates the payload shape and never applies the suggested move.
Random chooses an empty intersection. Trained models use the Python game state
and return `null` for terminal positions; they reject unsupported board sizes
with 422. The frontend checks and applies suggestions using the same rules as
human moves. Requests are trusted to describe the current turn accurately.
Python environments used for training and terminal play keep their own rules.

### Configuring web players

The server loads every `.yaml` or `.yml` file in `configs/routes/` at startup:

```yaml
id: actor_critic
name: Actor Critic
run_dir: runs/torch_actor_critic
algorithm: actor_critic
board_sizes: [13]
```

`algorithm` is `actor_critic` or `sarsa`. `run_dir` is relative to the repository
root or absolute. Models load from `<run_dir>/checkpoint.pt`; train both example
runs before starting the server with the default route directory. A missing or
incompatible checkpoint stops startup with its route-config filename. Old NumPy
checkpoints are incompatible with the new observation and Q-head architecture;
start fresh Torch runs. Existing NumPy run directories are left intact.

Each route exposes `/api/move/<id>`. IDs must be unique; `human` and `random` are
reserved. The linear model requires the configured `BOARD_SIZE` (currently 13),
while built-in players support sizes 1–19. Inference converts browser players
`1`/`-1` to game players `1`/`2`, checks the board's authoritative turn, and uses
greedy evaluation with legal masking. Cached models are never trained by requests;
restart the server to load a newer checkpoint.

### Training

Run from the repository root:

```bash
uv run python -m scripts.train configs/train/one_step_actor_critic.yaml
uv run python -m scripts.train configs/train/one_step_td_action_value.yaml
```

The first config trains actor-critic; the second trains one-step SARSA. Both use
player-relative own-piece/opponent-piece observations, with no empty fraction.
Policy logits and Q values follow row-major board indices.

```yaml
save_path: runs/torch_sarsa
num_episodes: 1000
algorithm: sarsa
device: cpu
seed: 543
resume: false
strategy_kwargs:
  epsilon: 0.2
epsilon_min: 0.01
epsilon_decay: 0.999
learner_kwargs:
  discount: 0.99
  learning_rate: 0.01
```

`learner_kwargs` configures the Torch learner, including optional gradient clipping
with `max_grad_norm`. Actor-critic supports `value_loss_weight`; a single optimizer
updates the combined policy and value loss. `strategy_kwargs` configures action
selection (currently `epsilon` for SARSA, no options for policy sampling). Unknown
options fail explicitly. SARSA epsilon decays once per completed episode under
the trainer's schedule. Discounting advances once per player decision, including
each placement within a two-stone turn.

The online trainer collects one stone at a time, adapts per-player transitions,
encodes them, and updates the learner. SARSA waits for the actual next action;
actor-critic does not. Both players receive terminal credit. Other collection and
fitting schedules can use the same collector, models, and decision interface.

Checkpoints are saved every `checkpoint_interval` episodes (default 100) and at
the end of `train_multiple()`. They include model/optimizer state, completed episode
and update counts, RNG state, exploration state, learner temporal state, and logs.
Set `resume: true` to continue an existing checkpoint; `num_episodes` means that
many **additional** episodes. Existing Torch checkpoints are never overwritten by
an accidental fresh run. Resume is supported between episodes, not mid-episode.
CSV logs and optional plots are written under `<save_path>/logs`; use
`plot_metrics: false` to skip plots. Paths are relative to the working directory.

### Validation

```bash
uv run pytest
node --test tests/display/test_game.mjs
```

Tests cover game rules, collection boundaries, per-player terminal credit,
analytical learner updates, checkpoint continuation, configuration, and web
inference. Short runs check integration rather than learning quality. Eligibility
traces, rollout algorithms (KLENT/PPO), and search (MCTS) are separate next steps;
they still need their own correctness checks and scheduling/data components.
