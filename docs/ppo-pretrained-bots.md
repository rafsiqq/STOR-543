# Pretrained PPO bots

Two PPO bots, a ResNet and a ResTNet, that learn to defend before they learn
from their own games. In the browser they are the **PPO pretrained** entries
under the PPO method.

| Folder | Contents |
| --- | --- |
| `runs/ppo_pretrained/resnet` | ResNet after pretraining and 3,500 PPO games |
| `runs/ppo_pretrained/restnet` | ResTNet after pretraining and 2,000 PPO games |

Each folder holds:

- `pretrained.pt`: the weights after stage 1 (supervised pretraining).
- `checkpoint.pt`: the full PPO checkpoint after stage 2. The browser loads this.
- `pretraining.yaml` and `training.yaml`: the settings for each stage.

The checkpoints are Git LFS files. Install Git LFS before you clone or pull, or
the bots do not load.

## Why two stages

PPO from random weights learns to race: it builds its own line and never
blocks. The standardized PPO runs in `runs/ppo/resnet` show this. They lose all
100 games to the tactical player, and every loss is a four they could have
blocked.

An earlier two-stage attempt pretrained on the tactical player and then ran
PPO. Those bots blocked every four on a nearly empty board, but only 30 to 75
of 100 on a board with 28 extra stones, and PPO made that worse. The cause was
the pretraining data, which had too few positions and too few cluttered boards.
The method below fixes that.

## Architectures

Both networks read the same input: four 13 x 13 planes (own stones, opponent
stones, and two planes that say whether the player moves again after this
stone). Both have a policy head and a value head on a shared body.

| | ResNet | ResTNet |
| --- | --- | --- |
| Stem | 3 x 3 convolution, 64 channels | 3 x 3 convolution, 64 channels |
| Residual blocks | 6 | 8 |
| Attention layers | none | 3, with 4 heads each |
| Parameters | 458,243 | 717,699 |

- **Residual block:** two 3 x 3 convolutions with group normalization (8
  groups) and a skip connection.
- **Attention layers (ResTNet only):** the 169 board cells become tokens with a
  learned position added. Three pre-norm transformer encoder layers
  (feed-forward width 128, no dropout) run over them, and their output is added
  back to the convolution features. Convolutions see local shapes; attention
  lets any cell see any other cell in one step.
- **Policy head:** a 1 x 1 convolution that gives one logit per cell. Occupied
  cells are masked.
- **Value head:** a 1 x 1 convolution, a 64-unit hidden layer, and a tanh
  output between -1 and 1.

Both use the legacy shared-body model path (`model_kwargs` with
`architecture: resnet` or `restnet`), because ResTNet is not part of the
standardized `model:` selector.

## Stage 1: pretraining on the foresight tactical player

```bash
uv run python -m scripts.pretrain_foresight runs/ppo_pretrained/restnet/pretraining.yaml
```

**Teacher.** The tactical player with `foresight: true`. It wins when it can,
blocks fours with a set of stones that stops all of them, makes double threats,
and removes the opponent's chances to make one.

**Data.** 12,800 games give 482,662 positions. The first shard (14,239
positions) is held out for validation. Each game:

- starts from 0 to 60 stones placed at random, so many boards are cluttered;
- in 60% of games, plants a line of three to five stones for one player (and
  for both players in 30% of those), so threats appear often;
- is then played out by the teacher for both sides, with a random move in place
  of the teacher's move at a per-game rate between 0% and 30%.

**Targets.** The policy target is uniform over the teacher's best moves in the
position, even when a random move was played. The value target is the final
result of the game for the player to move.

**Loss.** Policy cross-entropy plus 0.5 times value mean squared error.
Positions where either player has a live four count four times in the policy
loss. These are 33% of the data.

**Optimization.** AdamW (weight decay 0.0001), batch size 256, learning rate
0.001 falling on a cosine schedule to 5% of that, gradient norm clipped at 1,
10 epochs (18,290 steps). Each batch is rotated or mirrored by one of the eight
board symmetries chosen at random.

**Stop and resume.** The script saves its state every 500 steps and on
`SIGTERM` or Ctrl-C. Run the same command again to resume. Generated data is
saved in shards and reused.

The runs used `device: mps` (Apple GPU). Change it to `cpu` or `cuda` on other
machines.

| Held-out accuracy | ResNet | ResTNet |
| --- | --- | --- |
| All positions | 90.2% | 92.5% |
| Positions with a live four | 96.4% | 97.7% |

A move counts as correct when it is one of the teacher's best moves.

## Stage 2: PPO

```bash
uv run python -m scripts.train runs/ppo_pretrained/restnet/training.yaml
```

PPO starts from `pretrained.pt` with a fresh optimizer.

| Setting | Value |
| --- | --- |
| Learning rate (Adam) | 0.00003 |
| Clip ratio | 0.1 |
| Epochs per rollout, batch size | 2, 64 |
| Games per rollout | 32 |
| Discount, GAE lambda | 0.99, 0.95 |
| Entropy weight | 0.003 |
| Value warm-up | first 10 updates train the value loss only |
| Reward shaping scale | 0.5 |
| Random opening stones | 8 |

**Opponent.** Half the games are self-play. In the other half the learner
plays one seat and learns only from that seat. For each stone of the opposing
seat, the foresight tactical player (with a 10% mistake rate) moves with a
probability called the move share; otherwise the learner's own policy moves.
The move share starts at 50%, rises with the learner's smoothed results, and
has a floor that climbs to 90% over 2,500 games. Both runs reached 100% within
about 600 games.

The small learning rate, small clip ratio, and value warm-up keep PPO from
overwriting what pretraining taught. Larger steps destroyed blocking in earlier
runs.

## Choosing the checkpoint

```bash
uv run python -m scripts.blocking_gate runs/ppo_pretrained/restnet/checkpoint.pt
```

The gate ran on a saved copy of each run every 500 games. It reports:

- **Fours blocked:** the bot gets a turn against an open four or a four capped
  at one end, on boards with 0, 12, or 28 extra stones, 100 positions each.
- **Games against the tactical player and the foresight tactical player,** from
  both seats after four random opening stones, with each loss labelled as a
  missed block (the four could have been stopped) or a double threat (it could
  not).

A checkpoint is kept only if blocking holds. The published ResNet is game
3,500 and the published ResTNet is game 2,000: the best results with blocking
intact. The ResTNet's later checkpoints won about as often but lost more and
blocked fewer fours (587 to 592 of 600).

## Results

100 games per opponent on 13 x 13. Losses are split into missed blocks and
double threats.

| Bot | Fours blocked (of 600) | vs tactical: W / D / L | vs foresight tactical: W / D / L |
| --- | --- | --- | --- |
| ResNet, pretrained then PPO | 600 | 38 / 60 / 2 | 52 / 48 / 0 |
| ResTNet, pretrained then PPO | 597 | 36 / 62 / 2 | 43 / 51 / 6 |
| ResNet, pretrained only | 600 | 19 / 78 / 3 | 24 / 64 / 12 |
| ResTNet, pretrained only | 600 | 17 / 75 / 8 | 21 / 63 / 16 |
| Standardized PPO ResNet, self-play | 8 | 0 / 0 / 100 | 0 / 0 / 100 |
| Standardized PPO ResNet, tactical | 52 | 0 / 0 / 100 | 0 / 0 / 100 |

| Bot | Missed-block losses (of 200 games) | Double-threat losses (of 200 games) |
| --- | --- | --- |
| ResNet, pretrained then PPO | 2 | 0 |
| ResTNet, pretrained then PPO | 2 | 6 |
| ResNet, pretrained only | 1 | 14 |
| ResTNet, pretrained only | 0 | 24 |
| Standardized PPO ResNet, self-play | 200 | 0 |
| Standardized PPO ResNet, tactical | 200 | 0 |

- **Pretraining gives the defence.** The pretrained networks block every four
  in the test and draw most games.
- **PPO gives the attack.** It doubles the wins and removes most losses to
  double threats, which the pretraining teacher could not fully teach.
- **Most games are still draws.** The bots rarely lose but force a win in fewer
  than half their games against the tactical player.

## Limits

- The teacher looks one turn ahead. Longer forcing sequences are outside what
  the bots were taught; PPO has to find them.
- The gate uses 40 games per opponent during training, so differences of a few
  games between neighbouring checkpoints are noise.
- `checkpoint.pt` records `initial_model` as the path in this folder, so
  `resume: true` with the published `training.yaml` continues the run.
- Reward shaping and pretraining mean these bots are not comparable with the
  standardized 3,000-game runs. Report them separately.
