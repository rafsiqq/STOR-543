# Unified deep networks

## Goal and agreed decisions

Separate the prediction a model provides from the architecture used to compute it. Methods select required model roles, and training configuration selects either `cnn` or `feedforward`.

- There are exactly three roles: `value`, `action_value`, and `policy`.
- Each role owns its backbone and output head. Roles do not share parameters, including the actor and critic in actor-critic.
- All roles using a backbone family use the same central architecture definition. Sharing an architecture means constructing independent instances from the same settings, not sharing weights or initialization values.
- Method training configs select only the backbone family; they do not duplicate architecture settings or specify heads.
- Keep the existing `Prediction` interface and observation encoding so learner equations, collection, and replay need minimal changes.
- Include DQN in the common construction path. CNN is an architecture choice, not a DQN-specific model type.

Independent weights avoid direct interference between actor and critic gradients through a shared representation. Sharing weights can reduce computation and parameter count, but is not established as universally better for convergence or sample efficiency. This design makes no claim that independent weights are optimal for Connect6. Weight-sharing experiments are outside this implementation.

Relevant research: [Decoupling Value and Policy for Generalization in Reinforcement Learning (2021)](https://proceedings.mlr.press/v139/raileanu21a.html) and [Studying the Interplay Between the Actor and Critic Representations in Reinforcement Learning (2025)](https://arxiv.org/abs/2503.06343).

## Model contracts

| Role | Meaning | Prediction field | Output shape |
| --- | --- | --- | --- |
| `value` | State value V(s) | `values` | `[batch]` |
| `action_value` | Q(s, a) for every action | `action_values` | `[batch, actions]` |
| `policy` | Unnormalized action logits | `policy_logits` | `[batch, actions]` |

Use role-oriented modules such as `ValueModel`, `ActionValueModel`, and `PolicyModel`. Each composes a freshly constructed backbone with a suitable head. An internal `GameModel` container registers the required role models and combines their outputs into one `Prediction`. This container is integration plumbing, not a fourth prediction role.

For actor-critic, a forward pass evaluates two independent branches:

```text
observations -> policy backbone -> policy head -> policy_logits
             -> value backbone  -> value head  -> values
```

The existing combined actor-critic loss and single optimizer can remain: each branch receives gradients only through its own loss. Enumerating container parameters must include every trainable parameter exactly once. Bootstrap targets and actor advantages retain their existing detach behavior.

Policy heads return raw logits. Legal-action masking, softmax, sampling, and epsilon-greedy selection remain in selection/learner code. Value and action-value outputs remain unbounded initially.

## Backbones and heads

Keep the current flat, player-relative observation format as the external model input.

- Feedforward backbone: flat observations through configurable dense layers and activations, producing `[batch, features]`. Each role uses a linear output head of the appropriate size.
- CNN backbone: adapt the existing board-plane reshape and broadcast the two turn flags into constant spatial planes. Configurable convolution layers produce `[batch, channels, height, width]`.
- CNN policy and action-value heads: use a `1x1` convolution and flatten in row-major order, preserving the existing cell-to-action mapping.
- CNN value head: spatial pooling followed by a linear scalar output. Squeeze only the final scalar dimension, preserving batch size one.

Keep game-specific board reshaping and action layout under `src/game/models`. Generic learners under `src/rl` should depend on predictions rather than Connect6 architecture classes. Support device and floating-point dtype consistently in all branches.

## Configuration

Method training files select the family with one field:

```yaml
algorithm: actor_critic
model: cnn
```

The only architecture definitions live in these two files. Initial settings below are starting defaults, not tuned results.

`configs/models/cnn.yaml`:

```yaml
channels: [32, 32, 32, 32]
kernel_size: 3
activation: relu
```

`configs/models/feedforward.yaml`:

```yaml
hidden_dims: [256, 128]
activation: relu
```

Use same-size padding for CNN layers and validate supported kernel sizes. Resolve config paths relative to the repository/package location rather than the process working directory. Reject unknown families, unknown keys, invalid dimensions, and unsupported activations early. Do not allow method-specific architecture overrides in this change.

Keep DQN on `cnn` initially to retain its existing four-layer, 32-channel backbone structure. Other existing methods can explicitly select `feedforward` initially. Every method must support either family. A CNN policy and CNN value model therefore have identical backbone architecture settings but independent parameters and different heads.

## Method requirements

Define the following mapping once in the game integration layer:

| Method | Required roles |
| --- | --- |
| `td_lambda` | `value` |
| `sarsa` | `action_value` |
| `sarsa_lambda` | `action_value` |
| `dqn` | `action_value` |
| `actor_critic` | `policy`, `value` |
| `alphazero` | `policy`, `value` |

Self-play must request its own required roles rather than constructing an `actor_critic` model as a proxy. Validate the available roles at setup. Learners retain runtime output-shape checks for externally supplied modules.

## Checkpoints and loading

Store a versioned, fully resolved model specification: family, architecture parameters, roles, head settings, parameter-sharing policy, board dimensions, and observation encoding version. Training and checkpoint metadata must use the same resolved specification.

Evaluation and display reconstruct the model from the saved specification, not from an algorithm-dependent default or the current central YAML files. Resume validates the requested resolved specification against the saved one before restoring model and optimizer state; mismatches produce a clear error.

The initial migration should reject older model specifications with an explicit incompatibility message. Do not silently interpret old checkpoints using the new architecture. A legacy converter or loader can be added separately if needed; document that existing runs need fresh training for this design.

## Implementation plan

Each step is intentionally small and should leave a reviewable change. Keep temporary compatibility paths only until their callers migrate.

### 1. Define role and specification contracts

- Add the three canonical role identifiers and one method-to-role mapping.
- Define the resolved specification and its version, including independent role weights.
- Keep the existing `Prediction` fields and shapes.
- Check: method mappings include DQN and AlphaZero; invalid roles/specifications fail clearly.

### 2. Add central backbone configurations

- Add `configs/models/cnn.yaml` and `configs/models/feedforward.yaml`.
- Add a strict loader that resolves and validates one selected family.
- Keep loading separate from module construction so saved specifications can construct models without reading YAML.
- Check: both files resolve correctly, invalid settings are rejected, and loading is independent of the working directory.

### 3. Implement the feedforward backbone

- Add configurable dense layers with explicit input/output feature dimensions.
- Support the existing flat input, device, and dtype conventions.
- Check: batched feature shapes and gradient flow for a nontrivial hidden-layer configuration.

### 4. Extract the reusable CNN backbone

- Move observation-to-plane conversion and convolution layers out of `GameConvQModel` into reusable game model components.
- Keep spatial dimensions and observation semantics unchanged.
- Check: board-plane and turn-flag placement, output dimensions, and device/dtype propagation.

### 5. Implement the three role models

- Add value, action-value, and policy heads for both backbone feature layouts.
- Construct a new backbone instance for every role.
- Check: all six role/family combinations return the specified shapes for batch size one and larger batches; CNN action indices retain row-major order.

### 6. Add independent-role composition and construction

- Add the registered model container that returns a combined `Prediction`.
- Construct it from required roles and a resolved model specification.
- Replace algorithm-specific architecture selection in `src/game/models/construction.py` with role mapping plus family selection.
- Check: actor and critic parameter sets are disjoint; backpropagating either branch's loss leaves the other branch without gradients; optimizer parameter enumeration contains no duplicates.

### 7. Integrate standard training configuration

- Accept and validate `model: cnn | feedforward` in `scripts/train.py` and `GameTrainer`.
- Add explicit family selections to existing method YAML files, including DQN.
- Retain learner and strategy selection by algorithm while constructing all models through the common factory.
- Check: each standard method initializes with either family, missing/invalid selections fail clearly, and an actor-critic update trains both independent branches.

### 8. Adapt DQN to the common action-value model

- Replace construction of `GameConvQModel` with the common action-value role model using the configured family.
- Preserve the existing DQN replay behavior, legal-action masking, Huber loss, decision-step discounting, optimizer, warmup, and target-update cadence.
- Continue creating the target network by deep-copying the online model. Freeze it, keep it in evaluation mode, and exclude it from the online optimizer.
- Check: a replay update works with both families, changes online weights, leaves target weights unchanged before synchronization, and copies online weights at the configured synchronization step. Online and target parameters must never alias.

### 9. Integrate self-play and search

- Accept the same model-family selector in `GameSelfPlayTrainer` and its YAML config.
- Construct AlphaZero's independent policy and value branches from its own role requirements.
- Remove `GameLinearModel` annotations from `Connect6MCTSAdapter` in favor of the common model interface.
- Check: MCTS predictions and one search-batch learner update work for both families, including value perspective and legal-policy behavior.

### 10. Wire checkpoint specifications and resume

- Persist the resolved specification in both standard and self-play checkpoints.
- Build and validate resume models using that specification and the requested training settings.
- Restore the entire independent-role container, optimizer state, and DQN target state through their existing checkpoint paths.
- Check: round trips preserve predictions; DQN resume preserves target weights, replay, and counters; an incompatible or legacy specification fails before training resumes.

### 11. Update evaluation and display loading

- Replace algorithm-derived architecture reconstruction in `scripts/evaluate.py` and `src/display/methods.py` with construction from saved specifications.
- Preserve evaluation's current DQN scope while allowing either DQN backbone family.
- Retain algorithm, board, observation, and role compatibility validation for routes; leave architecture settings in the saved model specification.
- Replace the evaluation random opponent's old model construction through the common model path.
- Check: DQN evaluation and display load both families even after the central architecture YAML changes; incompatible route/checkpoint combinations still fail clearly.

### 12. Remove obsolete model paths and finish validation

- Remove `GameLinearModel`, `GameConvQModel`, their exports, and any temporary construction adapters once no callers remain.
- Update existing tests to use role-based construction and explicit backbone specifications.
- Update README examples and checkpoint compatibility notes.
- Run focused model, training-config, learner, DQN, self-play, evaluation, and display tests, then the full test suite.
- Check: no production path infers architecture from algorithm names, and every supported method can use either configured family.

## Completion criteria

- Public prediction roles are only value, action-value, and policy.
- A method config switches families by changing only `model`.
- Architecture settings have one source per family, with no per-method copies.
- Actor and critic share no parameters, despite using the same architecture definition.
- DQN uses the same action-value construction as SARSA and supports both families with an independent target network.
- Checkpoints fully describe their models and inference does not depend on current architecture YAML files.
- Existing learning semantics and action indexing remain covered by regression tests.
