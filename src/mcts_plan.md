# AlphaZero-style MCTS implementation plan

## Goal

Train a Connect6 policy/value network through MCTS-guided self-play on consumer hardware. Start with a correct, synchronous implementation and a small network, then improve measured throughput before increasing search or model size.

This adds a training workflow alongside the existing online SARSA and actor-critic workflows. The initial milestone is a working, resumable learning loop with verified search semantics; playing strength is evaluated separately.

## Existing framework

| Component | Role in the new workflow |
| --- | --- |
| `src/game/environment/simulator.py` | Reuse pure transitions from immutable state snapshots for the first search implementation. |
| `src/rl/plan/simulation_session.py` | Existing simulated stepping; MCTS additionally needs branching, tree storage, selection, and backups. Use direct simulator calls where simpler. |
| `src/rl/agent/agent.py` | Implement a planner-backed agent using the existing `act` interface. |
| `src/rl/models/prediction.py` | Reuse policy logits and scalar value outputs. |
| `src/rl/experience/decision.py` | Add a search decision carrying root visits and the training policy target. |
| `src/rl/collect/collector.py` | Reuse chronological game records and complete-game collection. |
| `src/rl/train/trainer.py` | Preserve the online trainer; introduce a separate self-play/replay trainer. |
| `src/rl/learn/learner.py` | Its chronological, consume-once contract does not fit replay. Add a batch learner alongside it. |
| `src/game/models/construction.py` | Extend architecture construction and checkpoint metadata for the new network. |
| `scripts/train.py` | Add configuration validation and dispatch for the new workflow. |

Keep search mechanics under `src/rl/`, Connect6 rules and encoding under `src/game/`, and scheduling in the trainer. Extract shared helpers only when there is an actual second use. Preserve existing algorithm behavior and checkpoint compatibility.

## Algorithm contract

- One action places one stone. Do not enumerate pairs of placements: a 13x13 empty board has 169 cells but 14,196 unordered pairs.
- A node's network value is from its player-to-move perspective. An edge's accumulated value and mean value are from its parent player's perspective.
- Negate a backed-up value only when the player changes. Consecutive placements by the same player preserve its sign.
- Terminal outcomes come from the actual winner: +1 for a win, 0 for a draw, -1 for a loss, expressed in the requested player's perspective. Never evaluate terminal leaves with the network.
- Use undiscounted final outcomes initially. Do not count a terminal reward and a terminal value twice.
- Mask illegal policy logits before normalization. Illegal actions have zero prior, visits, and target probability.
- Select edges with PUCT: `Q + c_puct * P * sqrt(N_parent) / (1 + N_edge)`. Define initialization and tie-breaking explicitly, including the first simulation.
- Store raw root visits separately from the target distribution and action-sampling distribution. Start with normalized visits as the policy target; apply temperature to action sampling.
- Collection uses root noise and a temperature schedule. Evaluation disables noise and selects the most visited action.
- Freeze self-play weights for each collection round. Invalidate trees and network caches when the model version changes.
- Start with fresh searches at every placement. Add subtree reuse after the basic loop is correct.

## Training loop

1. Freeze the current network for a self-play round.
2. Collect complete games, running MCTS at every placement.
3. Record each position's acting player, legal mask, search target, and model version.
4. Attach the final outcome from each recorded player's perspective.
5. Insert examples into a bounded replay buffer.
6. Sample replay minibatches and update the training network.
7. Refresh self-play weights for the next round; periodically evaluate and checkpoint.

Use spatial input planes for own stones, opponent stones, and stones remaining in the turn. Turn phase is derivable from occupancy in the current rules, but representing it explicitly avoids requiring the network to learn that bookkeeping.

The network has a shared convolutional trunk, spatial policy logits, and a scalar `tanh` value head. Optimize masked policy cross-entropy plus weighted value MSE, with configurable weight decay. Optimizer choice is independent of search; start with AdamW and expose learning rate and loss weights.

## Small implementation steps

Each step should remain independently reviewable. Add focused tests for algorithmic behavior rather than tests that only mirror implementation details.

### 1. Define search and training records

- [ ] Add configuration types for search, model, replay, and self-play scheduling.
- [ ] Define search results with action indices, raw visits, target probabilities, and root value.
- [ ] Add `SearchDecision` and a completed-game training example type.
- [ ] Specify array ownership, CPU storage, and serialization so replay never retains autograd graphs.

Done when shapes, perspectives, simulation-budget semantics, and configuration validation are explicit and covered by focused validation tests.

### 2. Add the Connect6 search adapter

- [ ] Expose player identity, legal indexed actions, pure transitions, terminal status, and outcome by perspective.
- [ ] Keep generic search independent of `GameState` and board constants.
- [ ] Use the current simulator and immutable states first.

Done when tiny fixed positions demonstrate same-player continuation, player changes, draws, and wins after either placement in a turn, without mutating the input state.

### 3. Implement serial PUCT search

- [ ] Add tree nodes and edge statistics under `src/rl/plan/`.
- [ ] Implement selection, lazy child creation, masked leaf evaluation, and backup.
- [ ] Evaluate each expanded nonterminal state once per tree; use exact terminal outcomes.
- [ ] Define initial values for unvisited edges and deterministic seeded tie-breaking.
- [ ] Accept a policy/value evaluator so tests can use fixed predictions.

Done when analytical toy trees verify visit accounting, priors, sign changes, same-player backups, terminal handling, and legal action selection.

### 4. Add collection and evaluation behavior

- [ ] Wrap search in a planner-backed game agent.
- [ ] Add collection-only Dirichlet root noise with configurable concentration and mixing weight.
- [ ] Add an early/late temperature schedule measured in placements.
- [ ] Keep noise separate from base priors and action sampling separate from stored targets.
- [ ] Reset search state explicitly between games.

Done when complete games run through the collector, evaluation is reproducible with fixed seeds, and stored targets are normalized and legal.

### 5. Add spatial encoding and a small network

- [ ] Add an AlphaZero observation encoder without changing existing linear-model encodings.
- [ ] Encode own stones, opponent stones, and one/two-stones-left turn phase.
- [ ] Implement a configurable residual CNN with spatial policy logits and bounded value outputs.
- [ ] Extend model specifications with architecture, observation version, board size, block count, and channel width.
- [ ] Choose normalization that works with small batches; avoid relying on training-mode batch statistics during search.

Done when batched outputs have correct shapes, values are bounded, perspective/turn-phase encoding is verified, and construction round-trips through metadata.

### 6. Construct outcome targets and replay

- [ ] Convert finished chronological game records into `(observation, legal_mask, policy_target, outcome)` examples.
- [ ] Assign outcomes using the player recorded at each position, including both placements in a turn.
- [ ] Add bounded FIFO replay with seeded uniform sampling and a minimum fill threshold.
- [ ] Store compact boards and targets on CPU; encode minibatches when sampled.
- [ ] Initially exclude unfinished/truncated games from final-outcome training and report their count.

Done when wins and draws label every recorded position correctly, capacity eviction works, and sampled tensors are detached from collection.

### 7. Implement the batch learner

- [ ] Add a replay-compatible learner outside the online transition-consumption contract.
- [ ] Implement masked policy cross-entropy, value MSE, weight decay, and optional gradient clipping.
- [ ] Log policy loss, value loss, policy entropy, value predictions, and gradient norms.
- [ ] Verify a fixed minibatch against a hand-computed loss and confirm useful gradient updates.

Done when repeated fitting can learn a tiny fixed dataset and illegal moves contribute no policy probability.

### 8. Connect a synchronous self-play trainer

- [ ] Collect a configured number of complete games using frozen weights.
- [ ] Insert targets, then train a configured number of minibatches.
- [ ] Track games, positions, new replay positions, sampled replay examples, updates, and model version separately.
- [ ] Express training intensity as sampled examples per newly generated position; handle rounding with a carried update budget.
- [ ] Dispatch the new trainer from the training script with a dedicated YAML config.

Done when a small seeded run completes multiple collection/training rounds while existing training tests remain green. A smoke run verifies integration, not learning quality.

### 9. Add checkpoint continuation

- [ ] Save model/optimizer state, replay contents, counters, configuration, sampling budget, and all relevant RNG states.
- [ ] Checkpoint at completed round boundaries initially; discard search trees.
- [ ] Validate model and rule metadata before loading; preserve protection against accidental fresh-run overwrites.
- [ ] Use atomic checkpoint replacement and record checkpoint format versions.

Done when a small interrupted/resumed run matches uninterrupted continuation under the same deterministic settings.

### 10. Add augmentation and strength evaluation

- [ ] Apply random square-board rotations/reflections to sampled boards, legal masks, and policy targets together.
- [ ] Verify action-index transformations and inverse transforms.
- [ ] Evaluate against random play, fixed previous checkpoints, and tactical positions.
- [ ] Swap colors, fix search budgets, report win/draw/loss counts and uncertainty, and track policy-only performance separately.
- [ ] Keep evaluation opponents fixed across comparisons; self-play loss alone is not a strength metric.

Done when reports distinguish training progress from extra evaluation search or color advantage.

### 11. Measure and improve simulation throughput

- [ ] Measure positions/hour, simulations/second, leaf evaluations/second, mean game length, and time in simulation, encoding, inference, and fitting.
- [ ] Profile the existing full-board win scan and eager representation construction.
- [ ] If simulation dominates, add a search-state fast path checking wins around the latest stone and deferring encoding.
- [ ] Verify optimized transitions against the reference simulator on randomized legal games.
- [ ] Reuse the selected subtree within a fixed model version; apply root noise once for each new root without repeatedly mixing old noise.

Done when optimization preserves results and produces measured gains on the target hardware.

### 12. Batch inference across games

- [ ] Refactor serial search to expose pending leaf evaluation requests and accept results back.
- [ ] Run multiple independent games and batch their pending leaves through one evaluator.
- [ ] Benchmark batch sizes and CPU/GPU inference before choosing defaults.
- [ ] If needed, add CPU worker processes with one GPU owner, bounded queues, and explicit worker seeds.
- [ ] Limit per-worker numerical-library threads to avoid CPU oversubscription.

Done when batching improves end-to-end self-play throughput and preserves serial correctness. Begin with one outstanding leaf per game; concurrent leaves within a single tree require additional collision handling.

## Initial configuration and tuning knobs

These are starting hypotheses, not measured hardware recommendations. Serial collection comes first; concurrent-game settings apply after batched search is available.

| Knob | Initial setting or experiment | Effect |
| --- | --- | --- |
| Board size | Existing 13x13 | Preserve the current game for the first implementation. |
| Residual blocks / channels | 2 / 32 | Small model; compare 4 / 64 after profiling. |
| Simulations per placement | 64; 8-16 for debugging | More search improves target quality at the cost of game throughput. |
| Concurrent games | 1 initially; benchmark 8-32 later | Provides independent leaves for inference batching. |
| Inference batch size | Benchmark CPU and GPU; try 8-64 on GPU | Trades inference throughput against waiting time and memory. |
| Training batch size | 128; reduce to 64 if needed | Controls optimizer throughput and activation memory. |
| Replay capacity | 50,000 positions | Balances diversity, memory use, and policy staleness. |
| Replay reuse | Start around 1 sampled example per new position; compare 1-4 | Higher reuse saves collection cost but can overfit old targets. |
| Collection round size | Configurable complete-game count | Larger rounds amortize scheduling but delay policy refresh. |
| Exploration | Expose `c_puct`, noise concentration/mix, and temperature schedule | Controls coverage and game diversity; tune with search budget. |
| Optimizer | AdamW; expose learning rate, weight decay, value weight, clipping | Controls fitting stability and relative learning of policy/value. |
| Precision | Float32 initially | Benchmark mixed precision after correctness; validate finite and normalized outputs. |
| Evaluation | Separate game count and simulation budget | Controls measurement cost without changing training generation. |

For example, 1,000 newly generated positions and eight updates of batch size 128 consume about one replay sample per new position. Eighty such updates consume about ten. Log this ratio explicitly.

Track replay age in model versions, draw rate, unique-game diversity, and search-policy entropy alongside throughput and playing strength. Increase network size or search budget when equal-time comparisons justify the cost.

## Later experiments

- **Smaller boards:** Parameterize board size consistently in rules, legal masks, action indexing, encoders, model construction, and checkpoints before adding a 9x9 setting. Keep six-in-a-row for Connect6 comparisons. Smaller boards change the strategic distribution, so transfer to 13x13 needs evaluation.
- **Network evaluation cache:** Key by full game state, turn information, and model version; bound memory. Cache predictions before experimenting with shared graph search statistics.
- **Playout-cap randomization:** Mix cheap searches with occasional full searches. Specify which positions supply policy/value targets and their weights; do not treat noisy low-budget targets as equivalent by accident.
- **Progressive widening or candidate restriction:** Potentially useful for large branching factors, but can miss tactical wins and defenses. Establish full legal-action search first and retain tactical regression tests.
- **Asynchronous self-play:** Add versioned actor snapshots, backpressure, and policy-lag metrics only after synchronous batching works.
- **Within-tree parallelism:** Requires handling duplicate pending leaves and temporary visit/value reservations; defer until independent-game batching is insufficient.
- **Browser integration:** Extend route validation and model loading to support an MCTS agent, exposing a separate inference search budget and loading architecture metadata from its checkpoint.

## References

- [AlphaZero: Mastering Chess and Shogi by Self-Play](https://arxiv.org/abs/1712.01815): policy/value learning from MCTS-guided self-play.
- [KataGo: Accelerating Self-Play Learning in Go](https://arxiv.org/abs/1902.10565): efficiency experiments including playout-cap randomization and policy-target improvements. Results in Go motivate experiments; they do not establish speedups for Connect6.
