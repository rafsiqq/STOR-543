# Revised RL Framework Plan

## Objective and agreed direction

Refactor the framework so that online TD, actor-critic, eligibility-trace methods,
rollout-based methods such as PPO and KLENT, and planning methods such as MCTS
can use the same environment and training infrastructure.

The learning implementation will use PyTorch. Supporting multiple numerical
engines is not a goal. NumPy remains appropriate for board storage and game
mechanics; conversion to Torch tensors happens at explicit model/batch boundaries.

This document is an implementation plan, not a change to the current runtime.

## 1. Component boundaries

Keep environment mechanics separate from decision-making and training. This is
more precise than dividing everything into learnable and unlearnable components:
collectors and planners generally have no learned parameters.

| Component | Responsibility | Owns |
| --- | --- | --- |
| Elements | Represent states, actions, and rewards | Domain data and validation |
| Environment | Execute actual game transitions | Current episode state and rules |
| Learned model | Predict policy logits, state values, and/or action values | Torch parameters and optional shared feature extractor |
| Agent | Choose an action from a state | Decision strategy, model reference, optional planner |
| Collector | Drive agent/environment interaction and assemble experience | Collection progress and pending trajectory records |
| Buffer | Retain and sample experience | Storage and retention policy |
| Learner | Improve the model from experience | Losses, Torch optimizers, traces, and algorithm-specific training state |
| Planner | Search simulated futures to inform decisions | Search tree, search budget, and simulation/evaluation references |
| Trainer | Coordinate collection and learning | Schedule, evaluation, logging, and checkpoint orchestration |

The agent, collector, and learner are separate components. The trainer wires them
together. The agent and learner normally reference the same learned model; an
algorithm may additionally require frozen snapshots or separate target models.

### Data flow

```text
Trainer
  -> Collector
       -> Agent.act(state) -> Decision
            -> Learned model and/or Planner
       -> Environment.step(action) -> environment result
       -> experience assembly -> rollout / transition stream / buffer
  -> Learner.update(experience) -> metrics and updated model parameters
  -> evaluation, logging, checkpointing
```

Collection does not inherently imply a parameter update. The trainer selects the
collection/learning schedule; the learner defines its data requirements and the
optimization work performed within an update. Avoid competing hidden schedules
inside the collector and learner.

## 2. Elements and environment mechanics

Retain the basic State, Action, and Reward concepts and existing game rules.

- Remove training history from the environment. Keep `current_state` where needed.
- Keep `reset()` and `step(action)` as the real interaction interface.
- Return an explicit step result containing next state, reward, termination, and
  truncation information. The collector combines it with the prior state and action.
- Preserve player-specific rewards for self-play; do not collapse an outcome to
  one scalar before its perspective is known.
- Distinguish true termination from a time limit or collection cutoff. A rollout
  cutoff does not itself mean the game terminated.
- Treat stored states as immutable snapshots, or copy mutable data when recording
  it. Future environment steps must not change past observations or targets.
- Expose legal actions and a stable action encoding for model outputs and masks.

### Simulation for planning

A learned prediction model and a game simulation model are different concepts.
Call the latter `GameSimulator` or an equivalent explicit name.

Provide a pure operation such as:

```python
simulator.transition(state, action) -> StepResult
```

The live environment can delegate to this operation and update its current state.
MCTS can call it on arbitrary branches without mutating the live game. Share rule
implementation between simulation and actual play.

## 3. Learned model interfaces

Use ordinary `torch.nn.Module` implementations with forward prediction methods.
Replace the framework-wide manual `get_gradient()` and `update(array)` contracts.
The learner performs differentiation and parameter updates.

Define small prediction capabilities rather than requiring every model to expose
every head:

- Policy: logits over the encoded action space.
- State value: V for a specified observation/player perspective.
- Action value: Q over actions, or selected actions with an all-action capability
  available to algorithms that require it.

PPO needs policy and V capabilities. KLENT needs policy and Q capabilities.
SARSA needs Q predictions and an action-selection strategy. MCTS can use a policy
prior and value evaluator, or operate with nonlearned rollouts.

Allow a shared feature extractor with multiple heads. Parameter ownership belongs
to the learner: shared parameters must not accidentally receive duplicate updates
from separate optimizers.

Specify observation encoding, batch dimensions, action ordering, legal masks,
dtype, and device at the model boundary. Keep environment objects out of network
forward methods by using a game-specific observation encoder.

## 4. Agent and decision interface

The agent is the decision-making facade, usable during training, evaluation, and
web inference without constructing a learner or collector.

```python
agent.act(state, *, mode) -> Decision
```

`mode` communicates collection/evaluation behavior without relying on a single
global exploration flag. Torch module train/eval mode and gradient tracking are
separate concerns and should be managed deliberately.

A Decision contains the action and optional typed metadata, for example:

- Behavior log probability and rollout-time value prediction for PPO.
- Improved-policy target distribution for KLENT.
- Search visit distribution for MCTS-based training.
- Policy version or snapshot identity where needed.

Metadata is captured when the decision is made. Do not reconstruct behavior
probabilities after weights have changed. Store detached, stable data rather than
retaining autograd graphs across environment interactions.

Action-selection strategies are composable: epsilon-greedy, sampling a policy,
KLENT's improved distribution, and planning can all use the same agent boundary.

## 5. Collector, experience, and buffers

The collector calls the agent and environment, records decisions and outcomes,
and assembles complete experience. It does not compute losses or update weights.

Support both bounded collection and streaming interaction:

```python
collector.collect(agent, environment, *, budget) -> Rollout
collector.iter_transitions(agent, environment) -> iterator
```

These are illustrative contracts. Final signatures should accommodate episode
completion, rollout cutoffs, and collector state that persists between calls.

### Experience contract

Separate raw environment transitions from derived learning samples. Preserve a
chronological record of actual steps before constructing per-player trajectories.

Experience should provide:

- State/observation, action, reward, and next state/observation.
- Termination, truncation, and sequence-boundary information.
- Episode, player, and trajectory identities.
- Decision metadata and legal-action masks where required.
- Elapsed environment steps or an explicit effective discount for aggregated steps.
- Optional executed next action for methods such as SARSA.

Complete transitions must not universally wait for a next action. SARSA-specific
assembly can attach the next executed action when it becomes available. Value-only
actor-critic and Q-learning do not need that readiness restriction.

Replace the universal `processed` flag with algorithm-appropriate consumption
rules. One sample can be used once by an online learner or repeatedly during a
bounded fitting phase.

Buffers remain separate storage components. Start with a chronological episode or
rollout buffer; add replay storage only when implementing an off-policy method.
Do not require every algorithm to implement the same sampling/retention scheme.

## 6. Learner interface and lifecycle

Rename the current algorithm-level `OptimizationMethod` concept to `Learner`.
Reserve `optimizer` for `torch.optim.Optimizer`.

The learner owns:

- Algorithm-specific target construction and losses.
- Differentiation, optimizer steps, gradient clipping, and training diagnostics.
- Eligibility traces or other persistent algorithm state.
- Target models or frozen references when required by the algorithm.
- Serialization of learning state needed for supported resume behavior.

The core operation is `update(experience) -> metrics`, with explicit episode or
trajectory lifecycle events when needed. Do not force a batch-only learner to
implement meaningless per-step updates or a stateless learner to maintain traces.
Use small capabilities/adapters instead of one large abstract class.

Keep return/advantage calculations as independently testable numerical utilities.
They may use Torch directly. A universal numerical backend abstraction is unnecessary.

## 7. Planner interface

```python
planner.plan(state, *, evaluator, budget) -> PlanResult
```

A PlanResult may include an action distribution, visit counts, and diagnostics.
The agent converts this result into a Decision under its selection strategy.

The planner has access to a branchable simulator. It must not advance the live
environment or perform learning updates during search. Define tree reuse/reset
behavior explicitly across real moves and episode boundaries.

For Connect6, consecutive nodes can belong to the same player. Backups must use
an explicit value perspective and change sign only when the perspective changes,
not automatically after every placement.

## 8. Trainer workflows

### Online one-step TD and actor-critic

```python
for sample in collector.iter_transitions(agent, environment):
    metrics = learner.update(sample)
```

The stream adapter supplies algorithm-required data, including the executed next
action for SARSA. Episode boundaries trigger relevant learner state resets.

### TD(lambda), SARSA(lambda), and actor-critic with traces

Use the online workflow with learner-owned eligibility traces. Keep trace state
separate for each player/trajectory even when parameters are shared. Reset or
finalize traces according to explicit boundary semantics.

The current policy `get_eligibility()` represents a log-policy gradient, not an
accumulated trace. Remove that naming ambiguity during migration. An optional
gradient capability for trace algorithms can be implemented using Torch autograd;
it should not dictate all model interfaces.

### PPO

Collect a rollout under a fixed behavior policy, compute advantages and return
targets, then perform minibatch optimization epochs. Preserve old log probabilities
and define bootstrap behavior at termination, truncation, and rollout cutoffs.
Frozen old-policy data must remain fixed throughout fitting.

### KLENT

Collect self-play with the improved distribution constructed from policy and Q
predictions. Preserve improved-policy targets and bootstrap information, construct
lambda-return targets, and fit policy cross-entropy plus selected-action Q error.
Refresh the on-policy buffer for the next collection/fitting iteration.

The policy used to collect is not simply the raw policy head. Keep that distinction
explicit in the decision strategy and in targets. Treat target distributions and
return targets as fixed during fitting, with deliberate stop-gradient boundaries.

### MCTS and search-based learning

Use a planner-backed agent during collection or evaluation. Plain MCTS does not
require a learner. A later AlphaZero-style learner can train on search distributions
and game outcomes using the same collection infrastructure.

## 9. Connect6 semantics to preserve and clarify

- Preserve one-stone opening, two-stone later turns, immediate wins, and draws.
- Preserve terminal credit for both players, including the loser's last decision.
- Preserve actual-next-action semantics for SARSA.
- Make per-player trajectory construction an explicit adapter, not hidden trainer
  behavior that all algorithms inherit.
- Choose the discount clock explicitly. Discounting per player decision differs
  from discounting per stone placement. If transitions skip opponent moves, store
  elapsed steps and accumulate intervening rewards consistently with that clock.
- Keep returns, values, and rewards in a declared player perspective. Handle
  terminal outcomes and any perspective conversion in one documented place.
- Keep actor discount counters and eligibility traces per trajectory. Shared model
  weights do not imply shared temporal state across players.
- Derive whose turn it is from authoritative game state rather than maintaining
  independent turn counters in both trainer and environment.

## 10. Torch-specific implementation rules

- Keep differentiable computation in Torch; avoid NumPy conversion inside losses.
- Run collection and target preparation with appropriate no-gradient boundaries.
- Use stable masked log-softmax/softmax and exclude illegal actions from losses
  and entropy calculations. Handle terminal states with no legal actions explicitly.
- Specify loss reductions and batch dimensions to avoid accidental broadcasting.
- Separate model evaluation mode from gradient disabling.
- Give components explicit RNG control; cross-engine reproducibility is not needed.
- Checkpoint model weights, optimizer state, counters, and algorithm state needed
  for the supported resume boundary. Initially support resume between episodes or
  collection/fitting iterations; exact mid-rollout resume can be deferred.
- Existing NumPy weights may need explicit conversion or fresh runs; do not load
  incompatible checkpoints silently.

## 11. Proposed source organization

```text
src/rl/
  elements/          # domain-facing state/action/reward concepts
  environment/       # environment and simulation contracts
  models/            # prediction capabilities and Torch model interfaces
  agent/             # Decision and action-selection strategies
  collect/           # collectors and trajectory assembly
  experience/        # transitions, rollouts, batch contracts, buffers
  learn/             # learner contracts, targets, concrete algorithms
  plan/              # planner contracts and MCTS
  train/             # orchestration, evaluation, checkpoint coordination
  log/               # diagnostics and reporting

src/game/
  elements/          # Connect6 state/action/reward
  environment/       # Connect6 rules, environment, simulator
  models/            # observation encoding and Torch networks
  agent/             # game-specific agent construction
  train/             # game-specific wiring/configuration
```

Treat this layout as a target, not a requirement to create empty packages up
front. Prefer composition and small protocols to deep inheritance hierarchies.

## 12. Migration sequence and acceptance criteria

1. **Define experience and mechanics contracts.** Remove environment history;
   introduce step results, Decision metadata, action encoding, and player/boundary
   semantics. Preserve existing game behavior.
2. **Add Torch models and a decision-only agent.** Port the existing linear models
   first, leaving richer networks for later. Replace hardcoded algorithm selection
   with explicit construction of model, strategy, and learner dependencies.
3. **Extract collection and trajectory assembly.** Move history ownership and
   per-player transition assembly out of the trainer. Preserve terminal loss credit
   and executed-next-action behavior.
4. **Port existing learners.** Implement one-step SARSA and actor-critic with Torch
   optimizers. Add explicit trajectory lifecycle handling. Update configuration,
   logging, checkpoints, and web inference integration.
5. **Validate online temporal state.** Add a trace-based learner to demonstrate
   correct per-player traces and episode resets.
6. **Validate rollout fitting.** Implement KLENT using policy/Q models, improved
   action distributions, lambda-return targets, and on-policy fitting. Pin the paper
   version and check the implementation against its equations and pseudocode.
7. **Add further algorithms independently.** Implement PPO through the rollout
   path and MCTS through the simulator/planner path. Neither should require changing
   environment rules or the basic agent contract.

Use focused behavioral checks at each stage:

- Existing game rule and training-transition tests remain valid or receive explicit
  updates for the new contracts.
- Every executed action receives the intended learning sample and terminal credit.
- Fixed small trajectories produce analytically expected returns, advantages, and
  trace behavior, including player changes and collection cutoffs.
- Targets and behavior metadata remain unchanged during fitting.
- Learner updates change the intended parameters, including shared heads correctly.
- Simulation leaves live environment state unchanged, and MCTS handles consecutive
  same-player moves.
- Checkpoint reload and inference work with the new Torch models.

Do not use short training-run win rates as the sole correctness test. Separate
algorithm correctness checks from longer learning-quality experiments.

## References

- [KLENT: Resource-Efficient Model-Free Reinforcement Learning for Board Games,
  arXiv v1](https://arxiv.org/html/2602.10894v1), especially Sections 4.1-4.3.
- [Original OpenReview link supplied for implementation](https://openreview.net/pdf?id=LfW4JRs5Tz).
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- [PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html).
