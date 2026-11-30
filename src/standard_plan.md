# Standard training and model configuration plan

## Agreed behavior

- New training configs select exactly one backbone: `feedforward` or `resnet`.
- Each model role keeps its own weights. Methods use the existing value, action-value, and policy roles.
- Architecture settings live in `configs/models/feedforward.yaml` and `configs/models/resnet.yaml`, shared across methods by configuration, with independent parameter instances.
- Training opponent is an explicit choice: `self_play` or `tactical`.
- Standard runs finish at 3,000 completed games and retain checkpoints at 1,000, 2,000, and 3,000 games.
- A game means one completed episode, including an episode ended by the configured truncation rule. Environment moves, optimizer updates, and AlphaZero rounds remain separate counters.
- Optimization uses a common configuration format, with method-specific defaults and restrictions.

All eleven implementation steps are complete. The examples below describe the implemented interface; see `README.md` for usage.

## Target configuration

```yaml
save_path: runs/dqn/resnet/self_play
algorithm: dqn
model: resnet
opponent: self_play
num_episodes: 3000
checkpoint_episodes: [1000, 2000, 3000]
device: cpu
seed: 543
resume: false
optimizer:
  name: adam
  learning_rate: 0.001
  weight_decay: 0.0
learner_kwargs:
  discount: 0.99
```

The training command stays:

```bash
uv run python -m scripts.train configs/train/dqn.yaml
```

To select feedforward, change `model` to `feedforward`. To train against the tactical player, use:

```yaml
opponent: tactical
opponent_kwargs:
  mistake_rate: 0.0
```

Tactical mode uses the tactical player for every move of the opposing seat in every game. Randomize the learner's seat using the run's seeded generator. Self-play uses the learner for both seats. Do not silently mix these modes through the existing opponent-rate or move-share defaults.

AlphaZero also uses `num_episodes: 3000`. Keep `games_per_round`, `updates_per_round`, search, and replay options specific to AlphaZero; rounds are an internal collection/update schedule rather than the run's duration unit.

`num_episodes` is the target cumulative game count for the command. Resuming a run saved at 1,000 games continues to 3,000, rather than adding another 3,000. Reject a target below the restored count; an equal target requires no additional training.

## Backbone design

Use the existing residual implementation as the starting point for a reusable ResNet backbone. Preserve its convolution/residual/GroupNorm structure, while adapting it to the standardized observation encoding and independent role models. Keep legacy model loading separate from new construction.

Target central ResNet config:

```yaml
channels: 32
blocks: 2
```

Use a four-plane input stem, followed by residual blocks with two same-size 3x3 convolutions, GroupNorm, ReLU, and an identity skip. Derive the GroupNorm group count deterministically as the existing implementation does: eight when channels are divisible by eight, otherwise one. Keep kernel size, normalization rule, and activation fixed initially and include their resolved identities in the saved architecture specification.

ResNet emits spatial features. Policy and action-value heads project to one score per board cell; the value head pools features and projects to one scalar. Feedforward retains its current role heads. Do not copy the legacy residual model's shared multi-head weights into the new role composition.

Keep observation semantics unchanged. In particular, do not bundle changes to turn flags or player perspective into this migration.

## Optimization policy

Standardize the interface and recorded settings, rather than requiring every method to use the same optimizer or learning rate.

Start with the existing method choices:

| Method | Default optimizer | Policy |
| --- | --- | --- |
| SARSA, one-step actor critic | SGD | Preserve current behavior; tune learning rate per method. |
| TD(lambda), SARSA(lambda) | Plain SGD | Require zero momentum and weight decay, matching the current eligibility-trace implementation. |
| DQN, PPO, KLENT | Adam | Preserve current method defaults initially. |
| AlphaZero | AdamW | Preserve current learning rate and weight-decay defaults initially. |

Resolve omitted optimizer settings through one method-default registry. Explicit values override defaults subject to method restrictions. Keep `max_grad_norm` in learner settings, with existing method defaults; expose and record it consistently without forcing a common threshold.

Move optimizer-owned settings, including learning rate and weight decay, out of `learner_kwargs` in new configs. Build the optimizer against the final composed model and pass it to the learner using its existing optimizer injection interface. Reject conflicting duplicate settings instead of choosing one silently. Preserve direct learner construction for existing tests and library callers.

Keep discounts, trace parameters, exploration, entropy/value weights, PPO clipping, replay sizes, target-update intervals, and search budgets method dependent. Do not add a learning-rate scheduler in this change.

For backbone comparisons, initially hold optimization and method settings fixed within each method, along with the opponent and seeds. Treat subsequent learning-rate tuning as a separate experiment. Equal game counts do not imply equal compute or update counts; report games, moves, updates, and elapsed time.

## Pretraining and comparison policy

The current pretraining path is supervised tactical imitation, implemented in `src/game/train/imitation.py`:

- Generate games with tactical preferred moves mixed with random legal moves. Noise is sampled per game; random opening stones can add position diversity.
- At each position, the policy target distributes probability uniformly across the tactical scorer's best moves, even when the played move is random.
- The value target is the final generated game's outcome from the acting player's perspective: win +1, draw 0, loss -1. It is a sampled outcome of the noisy players, not an optimal-play value.
- Train with Adam on policy cross-entropy plus weighted value mean-squared error. This updates the backbone and both heads.
- Save the resulting weights, architecture spec, and validation history. Standard training's `initial_model` loads matching weights and starts a fresh RL optimizer; this is initialization rather than a resumable pretraining checkpoint.

The consolidated pretraining example requests 500 training games, 50 validation games, eight epochs, up to 50% random-move noise, and eight random opening stones. Pretraining is not intrinsically specific to ResNet: the Python function accepts a model-family selector. Its loss requires policy and value outputs, so it does not directly support action-value-only methods or KLENT's policy/action-value role combination.

Use random initialization for the main feedforward-versus-ResNet comparison. Pretraining only ResNet would confound architecture with extra tactical supervision and training compute. Keep pretraining optional as a separately labeled experiment for both backbones, initially for policy/value methods only. Use the same generated training/validation positions, targets, seeds, and data budget for each backbone; report pretraining and RL budgets separately. Generate or cache one dataset rather than relying on architecture-dependent RNG consumption to reproduce the same examples.

Do not enable ResNet-only pretraining by default or add imitation targets for unsupported roles as part of this change. Training against the tactical opponent remains available independently of pretraining.

## Checkpoint behavior

Retain full resumable files at:

```text
runs/<run>/checkpoints/episode_1000.pt
runs/<run>/checkpoints/episode_2000.pt
runs/<run>/checkpoints/episode_3000.pt
```

Keep `checkpoint.pt` as the latest resumable state so existing evaluation and display paths continue to work. Existing periodic saves may continue updating this latest file without creating additional retained milestone files. Always save the final state, and deduplicate a final save that coincides with a milestone.

Milestone files contain the same full state as the latest checkpoint: resolved model specification, optimizer and learner state, replay/traces where applicable, counters, opponent settings and state, RNG state, and logs. Write files atomically and never overwrite an earlier milestone with later-game weights.

AlphaZero saves after updates at completed round boundaries. End a collection round early when necessary to land exactly on the next milestone or final game budget. Run that round's configured updates, record the actual games collected, and keep this boundary rule deterministic across resume. Do not label a checkpoint as game 1,000 when it contains 1,004 completed games.

## Tactical training and AlphaZero

Reuse `TacticalAgent` and the existing learner-seat trajectory support. Opponent actions advance the environment and contribute to returns, but are excluded from learner-owned decisions and policy losses. Preserve multi-move turn handling, reward perspective, and bootstrap intervals.

For AlphaZero tactical mode, the search agent controls the learner seat and the tactical agent controls the other seat. Keep search policies and training samples only for learner-controlled positions, with final outcomes in each sample's existing reference-player convention. Never manufacture search-policy targets for tactical moves. Self-play continues to train from both seats.

This tactical mode changes the data-collection opponent; it does not introduce a tactical-opponent model inside MCTS simulations. Record the opponent mode so the resulting experiment can be interpreted correctly.

## Implementation steps

Implement in order. Keep each step focused, run its relevant checks, and commit once those checks pass.

### 1. Add the standardized ResNet backbone

- Extract or reuse residual blocks without changing existing legacy model behavior.
- Add a four-plane ResNet backbone and central `resnet.yaml`.
- Validate positive integer channels and block count; reject unknown settings and unsupported dtypes.
- Include every architecture-defining choice in the resolved spec.
- Test spatial shape, batch size one, float64, input validation, gradients through the stem and residual path, and the identity skip.

### 2. Connect ResNet to the three independent roles

- Extend construction, specifications, and role heads to support ResNet.
- Make new training selection accept only `feedforward` and `resnet`; remove CNN from the new-config selector.
- Preserve reconstruction of existing CNN and legacy checkpoint specs through explicit compatibility paths. Never reinterpret CNN weights as ResNet weights.
- Test every role and method mapping with both new backbones, including PPO and KLENT.
- Verify actor/critic parameters and storage remain disjoint, and inference uses the saved spec without consulting current YAML files.

### 3. Add the explicit opponent selector for standard trainers

- Accept and validate `opponent: self_play | tactical`.
- Adapt existing opponent helpers to give tactical mode a full opposing seat, seeded seat randomization, and full tactical move share.
- Reject tactical-only kwargs with self-play and reject mixed-opponent curriculum knobs in the new binary interface.
- Preserve old mixed-opponent config behavior through a clearly separate legacy path where needed; reject contradictory old/new settings.
- Save resolved opponent settings and mutable state in checkpoint metadata/state.
- Test both seats, learner-only updates, multi-stone turns, outcomes, deterministic sampling, and invalid configs.

### 4. Support the same opponent choice in AlphaZero

- Compose search and tactical actions without requiring tactical actions to carry MCTS targets.
- Filter tactical positions before creating search training samples and replay entries.
- Preserve learner-position search policies and correct outcome perspective.
- Test completed games in both modes, legal search targets, tactical target exclusion, and seeded resume.

### 5. Add one optimizer config resolver

- Define validated optimizer names/settings and the method-default registry.
- Construct SGD, Adam, or AdamW after model construction and pass it into the relevant learner.
- Enforce trace-method plain-SGD restrictions and reject duplicated optimizer settings.
- Save fully resolved optimizer settings and validate compatibility before loading state.
- Test optimizer class and parameter ownership, role updates, invalid settings, trace restrictions, and optimizer-state round trips.
- Verify DQN's frozen target parameters are excluded from the optimizer.

### 6. Introduce an episode-based command budget

- Use `num_episodes` for all new training configs, including AlphaZero.
- Calculate remaining games from the restored cumulative count at the command layer; preserve existing lower-level APIs where practical.
- Let AlphaZero shorten a round at a budget boundary and log its actual game count.
- Keep legacy `num_rounds` configs explicitly supported or give a clear migration error; reject simultaneous episode and round budgets.
- Test fresh runs, resume, equal/invalid targets, and AlphaZero totals not divisible by `games_per_round`.

### 7. Retain episode milestone checkpoints

- Add validated `checkpoint_episodes` and atomic retained snapshot writes for both trainers.
- Require positive, strictly increasing, unique milestones within the configured total budget.
- Split AlphaZero collection rounds at milestones as well as the final budget.
- Keep latest-checkpoint saves and retained milestones distinct; avoid serializing the same large state twice when possible.
- Use small milestones such as 2, 4, and 6 in tests. Verify exact counters and weights, retained-file persistence, final-save deduplication, and latest-file behavior.
- Compare uninterrupted and resumed training across a milestone for standard and AlphaZero trainers, including tactical mode and a shortened AlphaZero round.

### 8. Migrate the standard run configs

- Provide a baseline config for each supported method using the new backbone/opponent interface and a 3,000-game total.
- Set retained milestones to `[1000, 2000, 3000]`.
- Move optimizer settings into the new block while preserving method-specific starting values.
- Use distinct output paths for backbone and opponent combinations to avoid mixing runs.
- Keep the initial migration scoped to the standard configs; consolidate experimental variants in the dedicated cleanup step below.
- Parse every migrated config and smoke-test construction for both backbones and opponents with short game budgets and small search settings.

### 9. Consolidate training YAMLs and retire obsolete variants

- Make reducing the number of training YAML files the primary cleanup task. Inventory their references in documentation, tests, scripts, and display configuration before removing files.
- Keep one canonical training YAML per supported method. Select backbone and opponent through its fields rather than maintaining separate feedforward, CNN, ResNet, tactical, opening, shaped, spliced, deep, and fine-tuning variants of each method.
- Remove redundant variant YAMLs, including the ResTNet (`restnet`) training variants. Fold any settings still needed for reproducible experiments into concise documented recipes or experiment notes before removing their config files.
- Consolidate pretraining YAMLs into one clearly named optional example for a supported policy/value method. Use its `model` selector for feedforward or ResNet instead of keeping architecture/depth-specific files. Keep pretraining separate from the baseline training configs.
- Update every active reference to a deleted config. Do not delete trained run directories, checkpoints, or metrics as part of config cleanup.
- ResTNet is outside the new two-backbone training interface. Avoid a broad model-code removal in this cleanup; keep compatibility code needed to read existing runs. Remove unused code only after checking consumers, as a separate focused change if necessary.
- Check that the retained YAMLs parse, referenced paths exist, and documentation no longer points to removed variants. Verify canonical configs can select both backbones and both opponents without adding more files.

### 10. Make optional pretraining consistent across backbones

- Adapt the retained pretraining example and construction path to the central backbone configs and independent role models.
- Validate policy/value role support before generating data and reject unsupported methods clearly.
- Allow both backbones to consume the same generated dataset and held-out validation games; record dataset identity, generation settings, seed, and training budget in the artifact.
- Verify initialization spec matching, update of both roles, validation-data separation, and fresh RL optimizer state when loading pretrained weights.
- Keep baseline configs unpretrained. Document a matched optional pretraining comparison without multiplying training YAMLs.

### 11. Verify checkpoint consumers and document usage

- Update evaluation/display network labels and verify loading retained milestone paths as well as `checkpoint.pt`.
- Confirm model reconstruction depends only on saved specs, including after central model configs change.
- Document changing backbone/opponent, optimizer defaults and exceptions, episode budgets, milestone paths, resume semantics, and optional pretraining.
- Run relevant model, training, opponent, checkpoint, evaluation, and display tests, then the full Python suite and existing frontend tests.
- Review the final diff for unintended changes to legacy experiments and learner update rules.

## Completion criteria

- Both new backbones work with all supported model roles without cross-role weight sharing.
- New configs expose the same model, opponent, optimizer, game-budget, and milestone concepts across methods.
- Each standard 3,000-game run retains independently loadable checkpoints at exactly 1,000, 2,000, and 3,000 completed games.
- Resuming preserves model, optimizer, opponent, replay, counters, and RNG behavior.
- AlphaZero tactical training never learns policy targets from tactical actions.
- Existing checkpoint consumers can reconstruct new models and still read supported old checkpoints.
- Canonical training YAMLs replace the redundant architecture/opponent/experiment variants, with active references updated and saved runs preserved.
- Baseline backbone comparisons start unpretrained; optional tactical imitation uses matched data and separate budget reporting for both backbones.
- Focused checks pass before each implementation commit, followed by the final regression suite.

## Implementation verification

- Each of the eleven steps was verified and committed separately.
- Full Python suite: 875 passed.
- Frontend tests: 9 passed.
- All 38 changed Python files passed syntax and import-header checks.
- Milestone tests cover exact saved counters, unchanged retained snapshots, interrupted/resumed equivalence, both backbones, both opponent modes, and shortened AlphaZero rounds.
- Canonical-config smoke tests cover all eight methods with both backbones and opponents.
- Consumer tests cover saved-spec inference without current YAMLs and retained milestone loading in evaluation and browser routes.
- Pretraining tests cover shared dataset identity, cached-data validation, supported roles, independent role updates, and fresh RL optimizer state.

Historical YAML variants are recorded in `docs/legacy-training-experiments.md`. Canonical baseline configs remain unpretrained. These checks verify integration and continuation, not playing strength or the result of a full 3,000-game experiment.
