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
backend; training code must also move models and tensors to a CUDA device.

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