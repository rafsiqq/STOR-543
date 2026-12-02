# Checkpoint numerical stability audit

Audited 60 milestone checkpoints across 20 runs. 0 checkpoints have numerical or integrity findings.

Checks use only checkpoint contents: floating tensors/scalars in saved state, cumulative embedded metric histories, strict model loading, and forward inference on a fixed seeded set of legal game positions from both player perspectives. DQN also probes its target network and up to 128 saved replay observations. No optimizer updates or external training logs are used.

All ranges below compare game 1,000 with game 3,000. Loss windows are the first and last 10% of logged records in the final checkpoint. Gradient norms are before clipping; some methods log averages over minibatches, so the fraction above the clipping threshold is a fraction of logged records, not necessarily the exact fraction of optimizer steps clipped. Large finite values, frequent clipping, and low policy entropy warrant review but do not alone prove divergence. Finite checkpoints and histories cannot certify convergence or playing strength, or reveal unlogged intermediate states.

| Run | Saved state / metrics / probes | Weight RMS 1000 → 3000 | Loss early → late | Max pre-clip gradient | Final Q/value max abs | Final logit max abs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| alphazero/feedforward/self_play | finite | 0.0602 → 0.0846 | 3.55 → 2.97 | 3.15 | 1.32 | 26.4 |
| alphazero/feedforward/tactical | finite | 0.0626 → 0.0799 | 2.68 → 1.77 | 2.02 | 1.34 | 83.1 |
| alphazero/resnet/self_play | finite | 0.0836 → 0.0947 | 2.98 → 2.56 | 33.3 | 1.27 | 30 |
| alphazero/resnet/tactical | finite | 0.0836 → 0.094 | 2.76 → 2 | 22 | 1.08 | 30.4 |
| double_dqn/feedforward/self_play | finite | 0.121 → 0.173 | 0.00758 → 0.0119 | 0.333 | 1.2 | — |
| double_dqn/feedforward/tactical | finite | 0.068 → 0.0925 | 0.0129 → 0.0156 | 0.292 | 2.01 | — |
| double_dqn/resnet/self_play | finite | 0.0968 → 0.183 | 0.0238 → 0.0252 | 8.86 | 1.18 | — |
| double_dqn/resnet/tactical | finite | 0.0826 → 0.0921 | 0.103 → 0.00853 | 7.9 | 0.931 | — |
| klent/feedforward/self_play | finite | 0.0514 → 0.0694 | 4.5 → 3.57 | 0.378 | 3.27 | 19.5 |
| klent/feedforward/tactical | finite | 0.0394 → 0.0396 | 5.11 → 4.99 | 0.446 | 2.93 | 16.1 |
| klent/resnet/self_play | finite | 0.0758 → 0.0771 | 4 → 1.57 | 8.53 | 2.04 | 15 |
| klent/resnet/tactical | finite | 0.0754 → 0.0756 | 4.4 → 1.87 | 12.1 | 2.14 | 9.94 |
| ppo/feedforward/self_play | finite | 0.0497 → 0.0654 | 0.18 → 0.177 | 19.1 | 0.986 | 58.5 |
| ppo/feedforward/tactical | finite | 0.0379 → 0.0394 | 0.2 → 0.0518 | 22.1 | 1.52 | 60.6 |
| ppo/resnet/self_play | finite | 0.0782 → 0.0805 | 0.213 → 0.118 | 60.5 | 0.772 | 15.5 |
| ppo/resnet/tactical | finite | 0.0754 → 0.0762 | 0.255 → 0.0596 | 22.9 | 1.13 | 13.6 |
| sarsa/feedforward/self_play | finite | 0.036 → 0.036 | 0.0101 → 0.0186 | 3.22 | 0.144 | — |
| sarsa/feedforward/tactical | finite | 0.0361 → 0.0366 | 0.0302 → 0.048 | 2.62 | 0.767 | — |
| sarsa/resnet/self_play | finite | 0.0744 → 0.0743 | 0.0212 → 0.0947 | 59.7 | 0.632 | — |
| sarsa/resnet/tactical | finite | 0.0744 → 0.0744 | 0.0292 → 8.74e-05 | 49.5 | 1.27 | — |

Detailed per-checkpoint, per-layer, per-metric and probe statistics are in `details.json`. Probe magnitudes are computed over the fixed legal-position set; raw logits are unbounded and should not be interpreted as rewards. Tactical difficulty schedules make loss curves nonstationary.

## Review indicators

- runs/ppo/feedforward/self_play: concentrated policy on the probe positions (mean entropy 0.167 nats; mean top-action probability 94.0%). Check playing strength before deciding whether this is useful confidence or policy collapse.
- runs/sarsa/resnet/self_play: late absolute mean loss is 4.46× the early mean (0.02124 → 0.09465). This is a learning-dynamics review flag, not a non-finite failure.

The review thresholds above (3× late/early loss and entropy below 0.3 nats with mean top-action probability above 90%) are descriptive heuristics, not statistical tests or universal divergence criteria.
