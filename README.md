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
`POST /api/move/alphazero`, backed by `runs/alphazero/checkpoint.pt`.

### Training

Run from the repository root:

```bash
uv run python -m scripts.train configs/train/one_step_actor_critic.yaml
uv run python -m scripts.train configs/train/one_step_td_action_value.yaml
uv run python -m scripts.train configs/train/sarsa_lambda.yaml
uv run python -m scripts.train configs/train/dqn.yaml
uv run python -m scripts.train configs/train/ppo.yaml
uv run python -m scripts.train configs/train/klent.yaml
```

The first config trains actor-critic; the second trains one-step SARSA. The third
trains SARSA(lambda) with accumulating eligibility traces and epsilon-greedy
action selection. The fourth trains a convolutional DQN with epsilon-greedy
online collection, replay, and a hard-synced target network. All use
player-relative own-piece/opponent-piece observations, with no empty fraction.
Policy logits and Q values follow row-major board indices.

DQN treats each stone placement as one decision. Its initial CPU settings are in
`configs/train/dqn.yaml`; replay warmup starts at 2,000 transitions, then one
minibatch update runs every four newly stored transitions. The target network
syncs every 500 gradient steps. Tune these values only after measuring runtime.
For each sampled transition, DQN uses
`target = reward + discount ** decision_steps * max_legal_target_q`; terminal
and non-bootstrapped truncated rows use reward alone. It uses Huber loss and
stores replay in checkpoints for resume continuity.

```yaml
save_path: runs/torch_sarsa
num_episodes: 1000
algorithm: sarsa
model: feedforward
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

Standardized training configs select `model: cnn` or `model: feedforward`, independently
of the algorithm. Architecture settings live only in `configs/models/cnn.yaml`
and `configs/models/feedforward.yaml`. The CNN uses same-size convolution layers;
the feedforward network uses dense hidden layers. Both support `relu`, `tanh`,
and `gelu` activations. DQN defaults to CNN in its example config; other examples
select feedforward. Changing only `model` switches the backbone family.

Models have three roles: `value`, `action_value`, and `policy`. TD(lambda) requires
value; SARSA, SARSA(lambda), and DQN require action-value; actor-critic, PPO, and
AlphaZero require policy and value; KLENT requires policy and action-value. Each role owns an independent backbone and output head.
Actor and critic use the same architecture settings with separate weights. A single
optimizer can update both roles from their combined loss without sharing parameters.

Checkpoints store a versioned, fully resolved model specification. Evaluation and
browser routes reconstruct the saved architecture without reading the current
model YAML. Resume requires the requested configuration to match the saved one,
so changing a central model config requires a new training run. Standardized resume and
`build_from_spec` reject legacy specifications. Existing configs without `model`
retain their original architectures and checkpoint formats through the compatibility
module in `src/game/models/legacy.py`. Evaluation and browser routes validate and
load either complete format; weights are never converted between formats.

PPO and KLENT support both standardized families, with independent parameters for
each role. Use `configs/train/ppo_cnn.yaml`, `ppo_feedforward.yaml`, `klent_cnn.yaml`,
or `klent_feedforward.yaml`. Pretraining also accepts `model: cnn` or
`model: feedforward`; fine-tuning must select the same family and settings.
`model_kwargs` applies only to configs that omit `model`; combining it with a
standardized family is rejected.

The observation encoder's two `next_turn` flags currently use
`(stones // 2) % 2`, while the game turn rule is `((stones - 1) // 2) % 2`.
Consequently, the flags are inverted when the stone count is even. This behavior
is intentionally preserved so existing checkpoints keep their meaning. Any
future correction must use a new observation-spec name rather than silently
changing `own_opponent_next_turn_v1`, the explicit encoding name in unified specs.
The network refactor preserves the existing encoding behavior.

The online trainer collects one stone at a time, adapts per-player transitions,
encodes them, and updates the learner. SARSA waits for the actual next action;
actor-critic does not. Both players receive terminal credit. Other collection and
fitting schedules can use the same collector, models, and decision interface.

Checkpoints are saved every `checkpoint_interval` episodes (default 100) and at
the end of `train_multiple()`. They include model/optimizer state, completed episode
and update counts, RNG state, exploration state, learner temporal state, and logs.
DQN checkpoints also include the target network and the full replay buffer for
resume continuity. The example capacity of 25,000 is roughly 75 MiB per checkpoint,
below GitHub's 100 MiB regular Git file-size limit. The replay capacity, rather than
the episode count, bounds replay storage.
Set `resume: true` to continue an existing checkpoint; `num_episodes` means that
many **additional** episodes. Existing Torch checkpoints are never overwritten by
an accidental fresh run. Resume is supported between episodes, not mid-episode.
CSV logs and optional plots are written under `<save_path>/logs`; use
`plot_metrics: false` to skip plots. Paths are relative to the working directory.

### MCTS self-play training

```bash
uv run python -m scripts.train configs/train/alphazero.yaml
```

`algorithm: alphazero` selects `GameSelfPlayTrainer`. Each round collects
`games_per_round` complete self-play games with unchanged network weights, stores
the root search policies and player-relative outcomes in replay, then performs
`updates_per_round` minibatch updates. Both players share the same policy/value
model container, whose policy and value roles have independent weights.
`model: cnn` or `model: feedforward` selects the same central architecture
definitions used by every other method.

`search_kwargs.max_simulations` controls search cost per placement.
`replay_kwargs.capacity` limits stored positions, and `replay_kwargs.min_size`
sets the warmup threshold. Fitting starts when replay contains at least both
`min_size` and `batch_size` positions. Updates skipped during warmup are not
carried forward. Sampling is uniform without replacement within each minibatch.
Incomplete or truncated games do not supply outcome training targets.

Collection samples directly from root visits, while evaluation selects the most
visited move. Root exploration noise and temperature schedules remain future
extensions. Training uses masked policy cross-entropy plus weighted outcome MSE,
with AdamW and optional gradient clipping configured through `learner_kwargs`.

`num_rounds` means additional rounds, including after `resume: true`.
`checkpoint_interval` is measured in rounds. Checkpoints at completed round
boundaries include the model, optimizer, replay, sampling and Torch RNG states,
counters, and logs. Resume validates the architecture, rules, search, replay,
learner, and collection/update schedule. An existing checkpoint is protected
against accidental fresh-run overwrites.

Logs include game lengths/outcomes, policy/value losses, replay size, generated
and sampled position counts, and sampled examples per new position. Adjust
`games_per_round`, `updates_per_round`, and `batch_size` together to control replay
reuse. Short runs verify integration; measure playing strength separately.

### Validation

```bash
uv run pytest
node --test tests/display/test_game.mjs
```

Tests cover game rules, collection boundaries, per-player terminal credit,
analytical learner updates, checkpoint continuation, configuration, and web
inference. MCTS tests cover analytical selection/backups, perspective conversion,
full-game collection, replay, batch losses, and self-play checkpoint continuation.
Short runs check integration rather than learning quality. PPO still needs its
own target construction and scheduling components.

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

It serves three purposes. In the browser it is the built-in **Tactical** player.
For measurement, it is a much stricter benchmark than the random player:

```bash
uv run python -m scripts.evaluate --checkpoint runs/dqn/checkpoint.pt --opponent tactical
uv run python -m scripts.evaluate --checkpoint runs/dqn/checkpoint.pt --opponent tactical --mistake-rate 0.5
```

For training, add `opponent_kwargs` to an online training config:

```yaml
opponent_kwargs:
  type: tactical
  rate: 0.5
  mistake_rate: 0.25
```

`rate` is the share of episodes played against the opponent; the rest are
self-play. In an opponent episode the learner is assigned Black or White at
random and learns only from its own decisions. Opponent stones are part of the
environment from the learner's view. Those episodes log `result_vs_opponent`
(+1 win, 0 draw, -1 loss). Opponent choices draw from the trainer's seeded
generator, so resuming continues exactly.

By default the opponent plays every stone of its seat. `move_share` mixes at
the level of single stones instead: each stone of the opposing seat comes from
the opponent with that probability and from the learner's own policy otherwise.
The learner still learns only from its own seat. A curriculum can raise the
share as the learner improves:

```yaml
opponent_kwargs:
  type: tactical
  rate: 0.5
  move_share: 0.1
  max_move_share: 1.0
  share_gain: 0.01
  share_smoothing: 0.02
  share_target: -0.2
  share_floor: 0.9
  share_floor_episodes: 5500
```

`move_share` is the larger of two values: a floor set by progress through the
run and a share earned by results. The floor rises linearly from `move_share`
to `share_floor` over the first `share_floor_episodes` episodes, so the
opponent gets harder even if the learner stalls. For the earned share, the
trainer keeps an exponential moving average of `result_vs_opponent`,
starting at -1 and moving `share_smoothing` of the way to each new result. After
every opponent episode, the earned share rises by `share_gain` times the amount by
which that average exceeds `share_target`. A short lucky streak barely moves
the average, a sustained lead raises the share faster the larger it is, and the
share never falls. `opponent_move_share` and `smoothed_result_vs_opponent` are
logged and saved in checkpoints.

### Pretraining on the tactical player

Self-play from random weights tends to settle on racing for six and never
learns to block. Pretraining gives a policy-and-value model the tactical
player's habits before reinforcement learning starts:

```bash
uv run python -m scripts.pretrain configs/pretrain/ppo_resnet.yaml
```

It plays tactical-against-tactical games in which each stone is replaced by a
random one with a per-game probability drawn from 0 to `max_noise`, labels every
position with the tactical player's best intersections, and fits the policy head
to those labels and the value head to the game result. It prints held-out
accuracy per epoch and writes the weights to `save_path`. Start any online
training run from them with:

```yaml
initial_model: runs/pretrained/ppo_resnet.pt
```

`model_kwargs` must match the pretrained model.

PPO can undo a pretrained policy quickly. For fine-tuning, use small steps
(lower `learning_rate`, `clip_ratio`, `epochs`, and `entropy_weight`; larger
`rollout_episodes`) and set `value_warmup_fits` in `learner_kwargs`: for that
many rollouts PPO trains only the value loss, so advantage estimates are
sensible before the policy starts to move. Keep `clip_fraction` in the logs
well under 0.2.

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

### Compatible shared model architectures

For existing configs that omit `model`, every algorithm can train on any compatible network. Add `model_kwargs` to a
training config to choose one:

```yaml
model_kwargs:
  architecture: resnet
  channels: 32
  blocks: 2
```

| Architecture | Heads | Options |
| --- | --- | --- |
| `linear` | policy, value, action value | none |
| `conv_q` | action value only | none |
| `conv_policy_q` | policy and action value | none |
| `resnet` | policy, value, action value | `channels` (default 32), `blocks` (default 2) |
| `restnet` | policy, value, action value | resnet options, plus `layers` (default 1), `attention_heads` (default 4) |

Without `model_kwargs`, DQN uses `conv_q`, KLENT uses `conv_policy_q`, and other algorithms use `linear`,
so existing configs and checkpoints are unchanged. The algorithm still decides
which heads the network has. `configs/train/actor_critic_resnet.yaml` is an example;
AlphaZero configs accept the same key.

The residual network reads the usual flat observation and reshapes it into four
board planes: own stones, opponent stones, and the two next-turn flags. A 3x3
convolution stem feeds `blocks` residual blocks. Policy and action-value heads
are 1x1 convolutions with one output per intersection in row-major order; the
value head ends in `tanh`. Normalization is per sample (group norm), so
single-transition online updates and batched updates behave the same.

`restnet` adds self-attention after the residual blocks. Each intersection becomes
one token with a learned position embedding; `layers` pre-norm Transformer encoder
layers let every intersection attend to every other, and their output is added back
to the residual features before the same heads. `channels` must be divisible by
`attention_heads`. Dropout is disabled so training and evaluation outputs agree.

Checkpoints record the architecture and its sizes. Web routes and
`scripts/evaluate.py` rebuild the network from the checkpoint, so route configs
need no architecture setting. Resuming requires the same `model_kwargs`.

To add an architecture, write the module under `src/game/models/` and register
its name and options in `src/game/models/construction.py`.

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

#### The PPO method used for the trained bots

PPO from random weights settled on racing for six and did not learn to block,
whatever opponent it trained against. The trained PPO bots therefore use two
stages:

1. **Pretrain on the deterministic tactical player** (supervised): the network
   learns to play the tactical player's move in each position.
2. **Fine-tune with PPO** from those weights: half self-play, half games in
   which a rising share of the opposing stones comes from the tactical player,
   with potential-based shaping, small policy steps, and a value warm-up.

```bash
uv run python -m scripts.pretrain configs/pretrain/ppo_restnet_deep.yaml
uv run python -m scripts.train configs/train/ppo_restnet_deep_finetune.yaml
```

`runs/ppo_restnet_deep_finetune` holds the result (4,000 PPO games after
pretraining), served as PPO / ResTNet in the browser. Over 200 games against the
full-strength tactical player it scored 29 wins, 0 draws and 171 losses; the
pretrained weights alone scored 16 wins, 33 draws and 151 losses. `runs/ppo` is
the earlier linear model trained by PPO from random weights; it beats the random
player and loses every game to the tactical player.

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
uv run python -m scripts.evaluate --checkpoint runs/dqn/checkpoint.pt --games 20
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
