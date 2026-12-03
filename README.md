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

Each trained player has a **Greedy** / **Sample** move selector. Greedy is the
default. Sample uses the checkpoint's current epsilon for SARSA, SARSA(lambda),
and DQN; the policy distribution for Actor Critic and PPO; KLENT's improved
policy with its saved alpha and beta; and MCTS visit probabilities for AlphaZero.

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

For trained models, include `"mode": "collect"` to sample or
`"mode": "evaluate"` for greedy selection. Omitting `mode` uses `evaluate`.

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

`algorithm` is `actor_critic`, `sarsa`, `sarsa_lambda`, `dqn`, `ppo`, `klent`, or `alphazero`. `run_dir` is relative to the repository
root or absolute. Models load from `<run_dir>/checkpoint.pt`; train the configured example
runs before starting the server with the default route directory. Invalid configs and missing or incompatible checkpoints are reported with their
route-config filenames and skipped; the remaining routes stay available. Checkpoints
from the earlier linear and DQN-specific CNN models are incompatible with the
unified model specification; start fresh runs. Existing run directories are left intact.

Each route exposes `/api/move/<id>`. IDs must be unique; `human` and `random` are
reserved. Trained models require the configured `BOARD_SIZE` (currently 13),
while built-in players support sizes 1–19. Inference converts browser players
`1`/`-1` to game players `1`/`2`, checks the board's authoritative turn, and uses
greedy evaluation with legal masking for actor-critic, SARSA, SARSA(lambda), DQN, PPO, and KLENT (greedy on its policy head).
Cached models are never trained by requests;
restart the server to load a newer checkpoint.

The `alphazero` route uses MCTS with the trained policy/value model. Its optional
`max_simulations` sets the inference search budget independently of training;
omitting it uses the checkpoint's search budget. Evaluation chooses the most
visited move without sampling or updating model weights. The example route is
`POST /api/move/alphazero`, backed by `runs/alphazero/feedforward/self_play/checkpoint.pt`.

### Training

Run from the repository root:

```bash
uv run python -m scripts.train configs/train/one_step_actor_critic.yaml
uv run python -m scripts.train configs/train/one_step_td_action_value.yaml
uv run python -m scripts.train configs/train/sarsa_lambda.yaml
uv run python -m scripts.train configs/train/td_lambda.yaml
uv run python -m scripts.train configs/train/dqn.yaml
uv run python -m scripts.train configs/train/dqn_ddqn.yaml
uv run python -m scripts.train configs/train/ppo.yaml
uv run python -m scripts.train configs/train/klent.yaml
uv run python -m scripts.train configs/train/alphazero.yaml
```

To train both backbones against both opponents concurrently:

```bash
uv run python -m scripts.train_parallel configs/train/one_step_td_action_value.yaml
```

This starts four SARSA runs: `feedforward`/`resnet` × `self_play`/`tactical`,
under `runs/sarsa/<backbone>/<opponent>`. Each directory contains its resolved
`training.yaml`, `train.log`, and normal training checkpoints. The base YAML is
unchanged. Pass multiple config paths to queue four runs per config, with at most
four training processes active at once. Use `--jobs 2` to limit concurrency,
`--threads 2` to allow two CPU threads per process (default: one), or `--dry-run`
to print configs without starting training. Use `--resume` when every selected
run already has a checkpoint; saved games count toward the configured budget.
The launcher rejects colliding output paths, existing checkpoints on fresh runs,
and backbone-specific `initial_model`/`model_kwargs` overrides. Ctrl+C stops child
processes; their last completed checkpoints remain available for resume.

Tactical training starts with 80% random moves, decreasing linearly to 0% after
2,500 completed games, then stays at full strength. The first game uses 80%;
after 1,250 games the rate is 40%; after 2,500 it is 0%. Each game's rate stays
fixed during its moves. The schedule counts games for AlphaZero too, including
each game within a multi-game round, and continues from saved progress on resume.
These are the default tactical settings, recorded in the launcher's generated YAML:

```yaml
opponent: tactical
opponent_kwargs:
  mistake_rate: 0.8
  mistake_rate_final: 0.0
  mistake_rate_episodes: 2500
```

Set only `opponent_kwargs: {mistake_rate: 0.5}` for a fixed 50% rate instead.
The launcher keeps these kwargs for tactical runs and omits them for self-play.
`opponent_mistake_rate` logs the rate for the next game at each completed-game
count. Evaluation and the browser tactical player still default to full strength.

The SARSA example clips gradient norms at `1.0` for both backbones to prevent
the non-finite losses observed with unclipped ResNet self-play updates.

There is one canonical training YAML per method, plus a Double DQN variant.
The first two select actor critic and one-step SARSA. All canonical runs start
from random weights, train for 3,000 completed games, and retain checkpoints at
1,000, 2,000, and 3,000 games.

```yaml
save_path: runs/sarsa/feedforward/self_play
algorithm: sarsa
model: feedforward
opponent: self_play
num_episodes: 3000
checkpoint_episodes: [1000, 2000, 3000]
device: cpu
seed: 543
resume: false
optimizer:
  name: sgd
  learning_rate: 0.01
  weight_decay: 0.0
learner_kwargs:
  discount: 0.99
strategy_kwargs:
  epsilon: 0.2
epsilon_min: 0.01
epsilon_decay: 0.999
```

Change `model` to `resnet` to select the other backbone. Change `opponent` to
`tactical` to train against the tactical player. When changing backbone, opponent,
or other training settings, choose a distinct `save_path`; paths are not expanded
automatically. Architecture settings live in `configs/models/feedforward.yaml`
and `configs/models/resnet.yaml`, independently of the method. Feedforward uses
configurable dense layers and activation. ResNet uses a four-plane 3x3 stem,
GroupNorm/ReLU, and configurable residual-block count and width.

Models have three roles: `value`, `action_value`, and `policy`. TD(lambda) uses
value; SARSA, SARSA(lambda), and DQN use action-value; actor critic, PPO, and
AlphaZero use policy and value; KLENT uses policy and action-value. Each role
owns an independent backbone and output head. ResNet policy/action-value heads
produce one score per intersection; its value head pools spatial features and
projects to a scalar. Feedforward uses linear output heads. Action indices are
row-major. Roles share architecture settings without sharing parameter storage.

The common `optimizer` block supports `sgd`, `adam`, and `adamw`. Defaults remain
method dependent:

| Methods | Optimizer |
| --- | --- |
| SARSA, actor critic, TD(lambda), SARSA(lambda) | SGD |
| DQN, PPO, KLENT | Adam |
| AlphaZero | AdamW |

Eligibility-trace methods require plain SGD with zero momentum and weight decay.
Optional optimizer settings are `momentum` for SGD, or `betas` and `eps` for Adam
and AdamW. Keep optimizer-owned settings out of `learner_kwargs` when an optimizer
block is present; duplicates are rejected. `learner_kwargs.max_grad_norm` controls
optional gradient clipping. Discounts, traces, exploration, replay, PPO losses,
and search budgets stay method specific. Canonical YAMLs record their initial
learning rates explicitly; the resolver supplies method defaults when omitted.

`configs/train/dqn_ddqn.yaml` uses the same training defaults as DQN, with
`learner_kwargs.double_q: true` and `target_clip: 1.0`. The online network
selects the best legal next action and the target network evaluates it;
training targets are clipped to `[-1, 1]`. Both options are recorded in
checkpoints and must match on resume. It uses `algorithm: dqn` and a separate
`runs/double_dqn/resnet/self_play` output directory. The historical trained
checkpoint at `runs/double_dqn/checkpoint.pt` remains unchanged.

For architecture comparisons, hold method settings, opponent, seeds, and data
budgets fixed within each method. Pretraining is a separate optional experiment.
The command prints cumulative games, environment moves, and optimizer updates,
plus elapsed seconds for this invocation. Equal game budgets can require different
compute and update counts.

`opponent: self_play` uses the learner on both seats. `opponent: tactical` assigns
the learner a seeded random seat each game, with the tactical player controlling
every move of the other seat. Only learner-owned decisions become learning
samples. Tactical mode accepts mistake-rate settings in `opponent_kwargs`;
self-play accepts no opponent kwargs. Binary opponent configs reject legacy
mixing/curriculum options instead of silently blending the modes.

DQN uses epsilon-greedy collection, replay, Huber loss, and an independent frozen
target model. Its canonical config warms replay up for 2,000 transitions, updates
every four stored transitions, and syncs the target every 500 gradient steps.
The target is `reward + discount ** decision_steps * max_legal_target_q`;
terminal and non-bootstrapped truncated rows use reward alone. The target network
is excluded from the optimizer. Each stone placement counts as one decision.

#### Checkpoints and resume

`num_episodes` is the target cumulative completed-game count for every method.
With `resume: true`, a run saved at 1,000 continues to 3,000; it does not add 3,000
more games. An equal target does no work, and a target below the restored count
is rejected. Completed truncated episodes also count toward this budget.
`num_rounds` has been retired with an explicit migration error.

The canonical schedule retains full resumable snapshots:

```text
<save_path>/checkpoints/episode_1000.pt
<save_path>/checkpoints/episode_2000.pt
<save_path>/checkpoints/episode_3000.pt
<save_path>/checkpoint.pt
```

`checkpoint.pt` is the latest state. Periodic saves also update it according to
`checkpoint_interval`: episodes for standard trainers, rounds for AlphaZero.
Retained snapshots are written atomically, are never overwritten by later states,
and include model/optimizer state, replay or traces, counters, opponent state,
RNG state, and logs. The final state is always saved; a final milestone is
serialized once. DQN includes its target model and replay, whose capacity bounds
checkpoint storage. CSV logs and optional plots live under `<save_path>/logs`;
`plot_metrics: false` disables plots.

Resume validates the saved model, opponent, optimizer, and milestone settings
before restoring state. Changing a central
model YAML requires a new run. Inference reconstructs the saved architecture
without reading today's YAML. Supported old CNN and shared-head checkpoints
retain their explicit compatibility loaders; weights are never reinterpreted as
ResNet weights. Canonical configs use the new independent roles. Configs omitting
`model` can still use the legacy construction path for old experiments.

To evaluate a milestone from both seats:

```bash
uv run python -m scripts.evaluate --checkpoint runs/dqn/resnet/self_play/checkpoints/episode_1000.pt --opponent tactical
```

To sweep all 60 retained checkpoints (SARSA, Double DQN, PPO, KLENT, and
AlphaZero × both backbones × both training opponents × three milestones):

```bash
uv run python -m scripts.evaluate_sweep --games 100
```

This runs 360 matchups against random and 20%, 40%, 60%, 80%, and 100% tactical
opponents, totaling 36,000 games with the default 100 games per matchup.
Tactical percentage is the probability of using the tactical rules per stone;
remaining moves are uniformly random. Games alternate the model's seat equally,
so `--games` must be even. AlphaZero uses MCTS with its saved search settings;
other models choose greedy legal moves. The same seed (default 543) initializes
each matchup's opponent RNG, and inference runs on CPU with one Torch thread.

Nested tqdm bars show completed matchups and games in the current matchup,
including elapsed time and estimated time remaining.

Results go to `reports/evaluation/win_rates.json` (override with `--output`).
The JSON has a flat `results` list with model, algorithm, backbone, training
opponent, checkpoint episode count/path, tactical percentage, search settings,
seed, games, W/D/L counts, and win/draw/loss rates in [0, 1]. Win rate is
`wins / games`, including draws in the denominator. Each completed matchup is
saved atomically; `complete` stays false until the whole sweep finishes.
Starting another sweep replaces the output as matchups finish.
Missing selected checkpoints are reported before evaluation starts.

Use filters for a smaller run:

```bash
uv run python -m scripts.evaluate_sweep --models sarsa ppo --backbones feedforward --training-opponents tactical --stages 3000 --games 20 --output reports/evaluation/subset.json
```

Generate win-rate figures from the saved evaluation JSON:

```bash
uv run python -m scripts.plot_evaluation
```

This writes six PNGs to `reports/evaluation/plots/`, one per tactical opponent
rate (0% random, 20%, 40%, 60%, 80%, and 100%). Each figure has five model rows and four
configuration columns: feedforward/self-play, feedforward/tactical,
ResNet/self-play, and ResNet/tactical. Each cell compares the 1,000-, 2,000-,
and 3,000-game checkpoints on a shared 0–100% win-rate scale.
Missing or duplicate results are reported rather than plotted as zero.
Use `--input` and `--output-dir` to change paths, or select a single rate:

```bash
uv run python -m scripts.plot_evaluation --tactical-percentages 60
```

Browser routes accept either `run_dir` for its latest checkpoint, or `checkpoint`
for a specific file, with paths relative to the project root:

```yaml
id: dqn_1000
name: DQN at 1000 games
algorithm: dqn
checkpoint: runs/dqn/resnet/self_play/checkpoints/episode_1000.pt
board_sizes: [13]
```

The observation encoder's two `next_turn` flags currently use
`(stones // 2) % 2`, while the game turn rule is `((stones - 1) // 2) % 2`.
The flags are inverted for even stone counts. This encoding behavior remains
unchanged under the saved name `own_opponent_next_turn_v1`; a future correction
must use a new observation-spec name.

### MCTS self-play training

`algorithm: alphazero` selects `GameSelfPlayTrainer`. Each round collects up to
`games_per_round` completed games with fixed weights, stores search policies and
player-relative outcomes in replay, then performs `updates_per_round` updates.
Policy and value roles have independent weights. Both backbone selectors and
both opponent selectors work with the same command and cumulative episode budget.

`search_kwargs.max_simulations` controls search cost per placement.
`replay_kwargs.capacity` limits stored positions, and `replay_kwargs.min_size`
sets warmup. Fitting requires at least both `min_size` and `batch_size` positions;
skipped updates are not carried forward. Sampling is uniform without replacement.
Incomplete/truncated games supply no outcome targets. Collection samples root
visits; evaluation selects the most visited move. Root noise and temperature
schedules remain future extensions.

Rounds end early at a retained milestone or the final game budget, then run their
configured updates before saving. Logs record each round's actual game count.
This rule is deterministic across resume, including when milestones do not divide
`games_per_round`. Keep the same milestone schedule in compared runs because it
can affect update timing.

In tactical mode only search-controlled learner positions enter replay; tactical
moves have no fabricated policy targets. MCTS simulations still use the existing
search model rather than a tactical-opponent model. The loss combines masked
policy cross-entropy and weighted outcome MSE, with the common optimizer block
and learner-specific gradient clipping.

### Validation

```bash
uv run pytest
node --test tests/display/test_game.mjs
```

To audit saved milestone checkpoints without separate CSV or console logs:

```bash
uv run python -m scripts.audit_checkpoints
```

The audit checks saved numerical state, embedded metric histories, and fixed legal
position probes, writing `reports/checkpoint_stability/report.md` and `details.json`.
For checkpoints you created and trust, `--trusted` enables faster pickle loading
of large replay/history payloads. The default uses PyTorch's restricted loader.
Finite state is evidence against numerical failure, not a test of playing strength.

Tests cover game rules, collection boundaries, per-player terminal credit,
analytical learner updates, checkpoint continuation, configuration, and web
inference. MCTS tests cover analytical selection/backups, perspective conversion,
full-game collection, replay, batch losses, and self-play checkpoint continuation.
Short runs check integration rather than learning quality.

### Eligibility trace learners

`algorithm: sarsa_lambda` learns action values online using accumulating
semi-gradient SARSA(lambda). `learner_kwargs.trace_lambda` sets lambda in [0, 1].
Its bootstrap uses the actual executed next action, including exploratory actions;
it does not substitute the greedy action or clear traces on exploration.
Nonterminal updates wait for that next action without advancing trace state.
With lambda zero it reduces to the existing one-step SARSA update.

The standard update is `z = gamma * lambda * z + grad Q(s, a)` followed by
`weights += learning_rate * delta * z`, with a detached bootstrap target.
Use plain SGD without momentum or weight decay. Optional gradient clipping changes
the update magnitude deliberately; it is disabled by default. Training uses the
same explicit episode-level epsilon schedule as one-step SARSA; web inference
uses greedy legal actions from the learned Q head.

The SARSA(lambda) examples replace the earlier TD(lambda) training and web configs
and use `runs/torch_sarsa_lambda`. Value-only TD(lambda) remains available as a
prediction baseline through `TDLambda` and `GameTrainer(algorithm="td_lambda")`.
It evaluates a fixed uniform random policy and does not improve action selection.

Each episode/player has its own detached trace tensors. Opponent moves do not
advance that player's trace clock. Collection cutoffs retain traces; termination
and environment truncation finalize the affected trajectory. SARSA truncation
bootstrapping requires an explicitly supplied next action; alternatively set
`bootstrap_on_truncation: false`. Episode reset clears all traces. For aggregated
transitions, the next trace decay uses the preceding transition's `decision_steps`;
game transitions currently span one player decision each.

Both learners share `TraceLearner` for trace accumulation and lifecycle handling.
Learner state dictionaries include active traces and their pending decay factors.
Trainer checkpoints remain restricted to episode boundaries. Tests compare fixed
trajectories against analytical lambda-return credit, interleave player updates,
and check resets, collection cutoffs, duplicates, and checkpoint continuation.

### Random opening positions

Self-play from an empty board can settle into one memorized line of play. Add
`environment_kwargs` to an online training config to start each game from a
random position instead:

```yaml
environment_kwargs:
  random_opening_stones: 8
```

Each episode places a uniformly random number of stones, from zero up to the
limit, on random legal intersections in normal turn order before the agent's
first decision. The limit must be below 11, so no opening can finish a game.
Opening stones are not agent decisions: they are not recorded, not learned
from, and not counted in `episode_length`. They draw from the trainer's seeded
generator, so resuming continues exactly. Without the option, games start empty
and existing checkpoints are unaffected.

### Tactical opponent

`TacticalAgent` is a rule-based Connect6 player that needs no training. For each
stone it counts stones in every line of six on the board and applies the first
rule that matches:

1. **Win:** if a line with no opponent stones can be completed with the stones
   left this turn, play in it.
2. **Block:** if the opponent could complete a line next turn (four or more of
   their stones and none of ours), play the empty intersection that sits in the
   most such lines.
3. **Build:** otherwise score every empty intersection by the lines through it,
   weighting our own open lines most and the opponent's open lines half as much.

Ties are broken at random. `mistake_rate` is the probability of ignoring the
rules and playing a uniformly random legal stone: 1.0 is the random player and
0.0 is full strength.

`foresight: true` adds one turn of lookahead for double threats, which the three
rules above cannot see. A double threat is a set of fours that needs more than
two stones to stop, so the opponent cannot answer it in one turn. With foresight
the player blocks existing fours with a set of stones that stops all of them,
plays a double threat of its own when it has one, and otherwise plays where it
removes the most double threats the opponent could make next turn. It is off by
default, so standardized runs are unchanged. Over 60 games against the default
player it scored 11 wins, 48 draws and 1 loss.

It serves three purposes. In the browser it is the built-in **Tactical** player.
For measurement, it is a much stricter benchmark than the random player:

```bash
uv run python -m scripts.evaluate --checkpoint runs/dqn/resnet/self_play/checkpoint.pt --opponent tactical
uv run python -m scripts.evaluate --checkpoint runs/dqn/resnet/self_play/checkpoint.pt --opponent tactical --mistake-rate 0.5
```

For training, select the opponent explicitly:

```yaml
opponent: tactical
opponent_kwargs:
  mistake_rate: 0.25
```

This uses a full tactical opposing seat in every game, randomizes the learner's
seat, and learns only from its own decisions. Standard trainers log
`result_vs_opponent` (+1 win, 0 draw, -1 loss). Opponent choices and state are
included in seeded checkpoint continuation. Legacy configs without an explicit
`opponent` selector can still use the old `type`, `rate`, and move-share curriculum
options; historical settings are recorded in
[the experiment reference](docs/legacy-training-experiments.md).

### Pretraining on the tactical player

Baseline comparisons start unpretrained. Optional supervised tactical imitation
is available for policy/value methods (actor critic, PPO, and AlphaZero):

```bash
uv run python -m scripts.pretrain configs/pretrain/tactical_imitation.yaml
```

The single example selects ResNet; change `model` to `feedforward` and choose a
separate output `save_path` to pretrain feedforward. Keep `dataset_path` and its
generation settings identical to compare architectures on exactly the same data.
The first invocation creates a cached dataset; subsequent invocations verify its
settings and fingerprint before reusing it. Changed generation settings require
a new cache path. Training and held-out validation games use separate seeded
generators, independently of network initialization.

Games mix tactical preferred moves and random legal moves, with per-game noise
up to `max_noise`. At each position the policy target distributes probability
uniformly across the tactical scorer's best moves, even when a random move was
played. The value target is the generated game's final outcome from the acting
player's perspective. This is an observed noisy-game outcome, not an optimal-play
value. Adam trains both backbones and heads with policy cross-entropy plus
weighted value MSE. Action-value-only methods and KLENT are rejected before data
generation because their roles do not match this loss.

The output stores weights, the resolved architecture, validation history, dataset
identity and generation settings, and the pretraining budget. Initialize a new
matching training run with:

```yaml
initial_model: runs/pretrained/ppo/resnet.pt
```

Both model family and resolved architecture must match. Initialization loads
weights and starts a fresh RL optimizer; resume restores the full RL checkpoint.
PPO and AlphaZero both support this initialization. Report pretraining data,
epochs, and compute separately from the 3,000-game RL budget. Pretraining only
ResNet would confound backbone effects with extra supervision.

### Reward shaping

Wins and losses arrive only at the end of a game, so early training has little
to learn from. `shaping_kwargs` adds potential-based shaping to an online
training config:

```yaml
shaping_kwargs:
  scale: 0.3
```

A position's potential is `scale * tanh(own line strength - opponent line strength)`
from the learner's perspective, and zero at terminal states. Line strength sums,
over every line of six that the other player has not entered, a weight that
grows fourfold per stone. Each transition's reward gains
`discount ** decision_steps * potential(next) - potential(current)`.

Because the bonus is a difference of potentials, it telescopes over a game to
minus the starting potential and cannot be accumulated by repeating a pattern;
with a discount of one it leaves the optimal policy unchanged. It rewards
extending a line and blocking an opponent's line at the moment they happen.
Keep `scale` well below the win reward of one. Shaped runs are not directly
comparable with unshaped runs, so label them. Logged `episode_reward` values are
always the unshaped game results.

### Legacy architecture compatibility

New training configs select `feedforward` or `resnet`, with independent weights
per role. Old shared-head `linear`, `conv_q`, `conv_policy_q`, `resnet`, and
`restnet` architectures remain in the compatibility module for existing runs.
ResTNet is not part of the new training selector. Evaluation and browser routes
load either supported saved format; neither depends on current central configs.
Old YAML variant settings are archived in
[historical training experiments](docs/legacy-training-experiments.md), rather
than maintained as parallel training files. Saved run artifacts are preserved.

### Proximal policy optimization

`algorithm: ppo` trains the policy and value heads from complete self-play games.
The trainer collects `rollout_episodes` games with a fixed policy, then the learner
runs `epochs` passes of `batch_size` minibatches over that rollout. Behavior
log-probabilities and values are computed once, before the first gradient step.

Advantages use generalized advantage estimation along each player's own
trajectory. A transition's next state is already that player's next decision, so
values are never negated between players. `trace_lambda` sets the GAE lambda:
zero gives one-step TD errors and one gives the discounted outcome minus the value.

The policy loss is the clipped surrogate with `clip_ratio`; the total loss adds
`value_loss_weight` times value MSE and subtracts `entropy_weight` times the
masked policy entropy. Illegal actions are masked in collection and in the loss.
Checkpoints include any unfinished rollout, so resuming continues exactly.
`ProximalPolicyOptimization.policy_loss` is the single method a KL-penalty
variant needs to override; `generalized_advantages` is shared.

#### Pretrained PPO bots

PPO from random weights settles on racing for six and does not learn to block.
The **PPO pretrained** entries in the browser (ResNet and ResTNet) therefore use
two stages:

1. **Pretrain on the foresight tactical player** (supervised): the network
   learns that player's move in about 480,000 positions, many of them on
   cluttered boards, with extra weight on positions where a four must be blocked
   or a win is available.
2. **Train with PPO** from those weights: half self-play, half games against
   the foresight tactical player, with small policy steps and a value warm-up.

```bash
uv run python -m scripts.pretrain_foresight runs/ppo_pretrained/restnet/pretraining.yaml
uv run python -m scripts.train runs/ppo_pretrained/restnet/training.yaml
uv run python -m scripts.blocking_gate runs/ppo_pretrained/restnet/checkpoint.pt
```

Pretraining stops cleanly on `SIGTERM` or Ctrl-C and resumes when run again.
`scripts.blocking_gate` measures how many fours a checkpoint blocks on cluttered
boards and whether its losses come from a missed block or a double threat; a
checkpoint is kept only if blocking holds. Architectures, settings, and results
are in [docs/ppo-pretrained-bots.md](docs/ppo-pretrained-bots.md).

### Extending the framework

The online trainers and eligibility-trace lifecycle tests form the baseline for new work.
Keep environment rules in the simulator, action choice in agents/strategies, and
losses and algorithm state in learners. Reuse chronological collection records;
choose trajectory adapters and storage according to each method's needs.
Add learners under `src/rl/learn/` and game prediction models under
`src/game/models/`.

PPO needs rollout target construction and a collect/fitting schedule that
holds behavior data fixed during optimization; `KLENT` shows one way to do this
inside the online trainer. MCTS uses a planner-backed agent,
branchable simulation, fixed-reference search values, and player-relative training
targets. Its synchronous self-play/replay coordinator shares game mechanics and
observation/action encoding without inheriting the online trainer's one-step
update schedule. Give each new method
its own analytical target/loss tests and boundary tests before assessing win rates.

To compare any trained model against the uniform-random player from both seats:

```bash
uv run python -m scripts.evaluate --checkpoint runs/dqn/resnet/self_play/checkpoint.pt --games 20
uv run python -m scripts.evaluate --algorithm klent --checkpoint runs/klent/checkpoint.pt --games 20
```

The algorithm is inferred from the checkpoint; optional `--algorithm` checks that it matches.
DQN plays greedily on Q values; KLENT plays
greedily on its policy head.

### KLENT

`algorithm: klent` implements KL and Entropy Regularized Policy Optimization, a
model-free self-play method without search. A convolutional model with the DQN
trunk (32 channels, 4 layers) has a policy head `pi` and an action-value head `Q`.
During collection, each placement samples from the improved policy

`pi'(a|s) ∝ exp((Q(s, a) + beta * log pi(a|s)) / (alpha + beta))`

over legal moves, the closed-form maximizer of
`E[Q] - beta * KL(pi' || pi) + alpha * H(pi')`. `beta` keeps policy updates gradual;
`alpha` keeps exploration. Both are set in `strategy_kwargs` and shared with the
learner; resume rejects changed values.

Each player's transitions form their own trajectory, as in SARSA(lambda). When a
trajectory ends, the learner stores the improved-policy targets and lambda-returns
built from `v(s) = sum_a pi'(a|s) Q(s, a)` bootstraps. Fitting starts once
`buffer_size` samples are stored and every open trajectory has finished, so behavior
data never changes mid-episode. It runs `epochs` shuffled passes of `batch_size`
minibatches over the masked loss `cross_entropy(pi', pi) + value_loss_weight * (Q(s, a) - G)^2`,
then clears the buffer. One fit counts as one learner update in the logs.

`learner_kwargs` sets `return_lambda` (default `exp(-1/8)`), `discount` (default 1),
`learning_rate` (Adam), `buffer_size`, `batch_size`, `epochs`, `value_loss_weight`,
`max_grad_norm`, and `bootstrap_on_truncation`. The example config uses the
paper's `alpha = 0.03`, `beta = 0.1`, and `lambda = exp(-1/8)`, with DQN-scale
buffers. Checkpoints include the partially filled buffer and the shuffling RNG.
Logs include losses, the mean lambda-return target, and the improved-policy
entropy.
