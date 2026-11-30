# Historical training experiments

These settings preserve the removed YAML variants for reference. New experiments use the canonical per-method configs, with `model: feedforward | resnet` and `opponent: self_play | tactical`. The historical shared-head architectures, CNN selectors, and mixed-opponent curricula below describe old experiments, not baseline comparisons. Saved runs and their compatibility loaders remain intact.

## Legacy PPO baseline

```yaml
save_path: runs/ppo_resnet
num_episodes: 2000
algorithm: ppo
device: cpu
seed: 543
resume: false
checkpoint_interval: 200
model_kwargs:
  architecture: resnet
  channels: 32
  blocks: 2
learner_kwargs:
  discount: 0.99
  trace_lambda: 0.95
  learning_rate: 0.0003
  clip_ratio: 0.2
  epochs: 4
  batch_size: 64
  rollout_episodes: 8
  value_loss_weight: 0.5
  entropy_weight: 0.01
  max_grad_norm: 0.5
```

The table records top-level overrides relative to this historical baseline. `remove` lists omitted baseline keys; nested mappings replace the corresponding whole mapping. Filenames identify the removed variants.

| Former config | Overrides | Remove |
| --- | --- | --- |
| `actor_critic_resnet.yaml` | `{"save_path":"runs/actor_critic_resnet","num_episodes":1000,"algorithm":"actor_critic","seed":118,"learner_kwargs":{"discount":0.99,"learning_rate":0.001,"max_grad_norm":1.0}}` | `["checkpoint_interval"]` |
| `klent_cnn.yaml` | `{"save_path":"runs/klent/cnn","num_episodes":1000,"algorithm":"klent","seed":1,"checkpoint_interval":100,"strategy_kwargs":{"alpha":0.03,"beta":0.1},"learner_kwargs":{"return_lambda":0.8824969,"discount":1.0,"learning_rate":0.001,"buffer_size":2048,"batch_size":128,"epochs":1,"value_loss_weight":1.0,"max_grad_norm":10.0},"model":"cnn"}` | `["model_kwargs"]` |
| `klent_feedforward.yaml` | `{"save_path":"runs/klent/feedforward","num_episodes":1000,"algorithm":"klent","seed":1,"checkpoint_interval":100,"strategy_kwargs":{"alpha":0.03,"beta":0.1},"learner_kwargs":{"return_lambda":0.8824969,"discount":1.0,"learning_rate":0.001,"buffer_size":2048,"batch_size":128,"epochs":1,"value_loss_weight":1.0,"max_grad_norm":10.0},"model":"feedforward"}` | `["model_kwargs"]` |
| `ppo_cnn.yaml` | `{"save_path":"runs/ppo/cnn","model":"cnn"}` | `["model_kwargs"]` |
| `ppo_feedforward.yaml` | `{"save_path":"runs/ppo/feedforward","model":"feedforward"}` | `["model_kwargs"]` |
| `ppo_resnet.yaml` | `{}` | `[]` |
| `ppo_resnet_deep_finetune.yaml` | `{"save_path":"runs/ppo_resnet_deep_finetune","num_episodes":4000,"checkpoint_interval":500,"initial_model":"runs/pretrained/ppo_resnet_deep.pt","model_kwargs":{"architecture":"resnet","channels":64,"blocks":6},"environment_kwargs":{"random_opening_stones":8},"opponent_kwargs":{"type":"tactical","rate":0.5,"move_share":0.1,"max_move_share":1.0,"share_gain":0.01,"share_smoothing":0.02,"share_target":-0.2,"share_floor":0.9,"share_floor_episodes":3600},"shaping_kwargs":{"scale":0.5},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":3e-05,"clip_ratio":0.1,"epochs":2,"batch_size":64,"rollout_episodes":32,"value_loss_weight":0.5,"entropy_weight":0.003,"value_warmup_fits":10,"max_grad_norm":0.5}}` | `[]` |
| `ppo_resnet_deep_pretrained.yaml` | `{"save_path":"runs/ppo_resnet_deep_pretrained","num_episodes":6000,"checkpoint_interval":500,"initial_model":"runs/pretrained/ppo_resnet_deep.pt","model_kwargs":{"architecture":"resnet","channels":64,"blocks":6},"environment_kwargs":{"random_opening_stones":8},"opponent_kwargs":{"type":"tactical","rate":0.5,"move_share":0.1,"max_move_share":1.0,"share_gain":0.01,"share_smoothing":0.02,"share_target":-0.2,"share_floor":0.9,"share_floor_episodes":5500},"shaping_kwargs":{"scale":0.5},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":0.0001,"clip_ratio":0.2,"epochs":4,"batch_size":64,"rollout_episodes":16,"value_loss_weight":0.5,"entropy_weight":0.03,"max_grad_norm":0.5}}` | `[]` |
| `ppo_resnet_openings.yaml` | `{"save_path":"runs/ppo_resnet_openings","num_episodes":4000,"checkpoint_interval":400,"environment_kwargs":{"random_opening_stones":8},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":0.0001,"clip_ratio":0.2,"epochs":4,"batch_size":64,"rollout_episodes":16,"value_loss_weight":0.5,"entropy_weight":0.03,"max_grad_norm":0.5}}` | `[]` |
| `ppo_resnet_pretrained.yaml` | `{"save_path":"runs/ppo_resnet_pretrained","num_episodes":6000,"checkpoint_interval":500,"initial_model":"runs/pretrained/ppo_resnet.pt","environment_kwargs":{"random_opening_stones":8},"opponent_kwargs":{"type":"tactical","rate":0.5,"move_share":0.1,"max_move_share":1.0,"share_gain":0.01,"share_smoothing":0.02,"share_target":-0.2,"share_floor":0.9,"share_floor_episodes":5500},"shaping_kwargs":{"scale":0.5},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":0.0001,"clip_ratio":0.2,"epochs":4,"batch_size":64,"rollout_episodes":16,"value_loss_weight":0.5,"entropy_weight":0.03,"max_grad_norm":0.5}}` | `[]` |
| `ppo_resnet_shaped.yaml` | `{"save_path":"runs/ppo_resnet_shaped","num_episodes":6000,"checkpoint_interval":500,"environment_kwargs":{"random_opening_stones":8},"opponent_kwargs":{"type":"tactical","rate":0.5,"mistake_rate":0.25},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":0.0001,"clip_ratio":0.2,"epochs":4,"batch_size":64,"rollout_episodes":16,"value_loss_weight":0.5,"entropy_weight":0.03,"max_grad_norm":0.5},"shaping_kwargs":{"scale":0.3}}` | `[]` |
| `ppo_resnet_spliced.yaml` | `{"save_path":"runs/ppo_resnet_spliced_smooth","num_episodes":6000,"checkpoint_interval":500,"environment_kwargs":{"random_opening_stones":8},"opponent_kwargs":{"type":"tactical","rate":0.5,"move_share":0.1,"max_move_share":1.0,"share_gain":0.01,"share_smoothing":0.02,"share_target":-0.2},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":0.0001,"clip_ratio":0.2,"epochs":4,"batch_size":64,"rollout_episodes":16,"value_loss_weight":0.5,"entropy_weight":0.03,"max_grad_norm":0.5}}` | `[]` |
| `ppo_resnet_spliced_shaped.yaml` | `{"save_path":"runs/ppo_resnet_spliced_shaped","num_episodes":6000,"checkpoint_interval":500,"environment_kwargs":{"random_opening_stones":8},"opponent_kwargs":{"type":"tactical","rate":0.5,"move_share":0.1,"max_move_share":1.0,"share_gain":0.01,"share_smoothing":0.02,"share_target":-0.2,"share_floor":0.9,"share_floor_episodes":5500},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":0.0001,"clip_ratio":0.2,"epochs":4,"batch_size":64,"rollout_episodes":16,"value_loss_weight":0.5,"entropy_weight":0.03,"max_grad_norm":0.5},"shaping_kwargs":{"scale":0.5}}` | `[]` |
| `ppo_resnet_tactical.yaml` | `{"save_path":"runs/ppo_resnet_tactical","num_episodes":6000,"checkpoint_interval":500,"environment_kwargs":{"random_opening_stones":8},"opponent_kwargs":{"type":"tactical","rate":0.5,"mistake_rate":0.25},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":0.0001,"clip_ratio":0.2,"epochs":4,"batch_size":64,"rollout_episodes":16,"value_loss_weight":0.5,"entropy_weight":0.03,"max_grad_norm":0.5}}` | `[]` |
| `ppo_restnet.yaml` | `{"save_path":"runs/ppo_restnet","model_kwargs":{"architecture":"restnet","channels":32,"blocks":2,"layers":1,"attention_heads":4}}` | `[]` |
| `ppo_restnet_deep_finetune.yaml` | `{"save_path":"runs/ppo_restnet_deep_finetune","num_episodes":4000,"checkpoint_interval":500,"initial_model":"runs/pretrained/ppo_restnet_deep.pt","model_kwargs":{"architecture":"restnet","channels":64,"blocks":6,"layers":2,"attention_heads":4},"environment_kwargs":{"random_opening_stones":8},"opponent_kwargs":{"type":"tactical","rate":0.5,"move_share":0.1,"max_move_share":1.0,"share_gain":0.01,"share_smoothing":0.02,"share_target":-0.2,"share_floor":0.9,"share_floor_episodes":3600},"shaping_kwargs":{"scale":0.5},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":3e-05,"clip_ratio":0.1,"epochs":2,"batch_size":64,"rollout_episodes":32,"value_loss_weight":0.5,"entropy_weight":0.003,"value_warmup_fits":10,"max_grad_norm":0.5}}` | `[]` |
| `ppo_restnet_deep_pretrained.yaml` | `{"save_path":"runs/ppo_restnet_deep_pretrained","num_episodes":6000,"checkpoint_interval":500,"initial_model":"runs/pretrained/ppo_restnet_deep.pt","model_kwargs":{"architecture":"restnet","channels":64,"blocks":6,"layers":2,"attention_heads":4},"environment_kwargs":{"random_opening_stones":8},"opponent_kwargs":{"type":"tactical","rate":0.5,"move_share":0.1,"max_move_share":1.0,"share_gain":0.01,"share_smoothing":0.02,"share_target":-0.2,"share_floor":0.9,"share_floor_episodes":5500},"shaping_kwargs":{"scale":0.5},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":0.0001,"clip_ratio":0.2,"epochs":4,"batch_size":64,"rollout_episodes":16,"value_loss_weight":0.5,"entropy_weight":0.03,"max_grad_norm":0.5}}` | `[]` |
| `ppo_restnet_openings.yaml` | `{"save_path":"runs/ppo_restnet_openings","num_episodes":4000,"checkpoint_interval":400,"model_kwargs":{"architecture":"restnet","channels":32,"blocks":2,"layers":1,"attention_heads":4},"environment_kwargs":{"random_opening_stones":8},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":0.0001,"clip_ratio":0.2,"epochs":4,"batch_size":64,"rollout_episodes":16,"value_loss_weight":0.5,"entropy_weight":0.03,"max_grad_norm":0.5}}` | `[]` |
| `ppo_restnet_shaped.yaml` | `{"save_path":"runs/ppo_restnet_shaped","num_episodes":6000,"checkpoint_interval":500,"model_kwargs":{"architecture":"restnet","channels":32,"blocks":2,"layers":1,"attention_heads":4},"environment_kwargs":{"random_opening_stones":8},"opponent_kwargs":{"type":"tactical","rate":0.5,"mistake_rate":0.25},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":0.0001,"clip_ratio":0.2,"epochs":4,"batch_size":64,"rollout_episodes":16,"value_loss_weight":0.5,"entropy_weight":0.03,"max_grad_norm":0.5},"shaping_kwargs":{"scale":0.3}}` | `[]` |
| `ppo_restnet_spliced.yaml` | `{"save_path":"runs/ppo_restnet_spliced","num_episodes":6000,"checkpoint_interval":500,"model_kwargs":{"architecture":"restnet","channels":32,"blocks":2,"layers":1,"attention_heads":4},"environment_kwargs":{"random_opening_stones":8},"opponent_kwargs":{"type":"tactical","rate":0.5,"move_share":0.1,"max_move_share":1.0,"share_gain":0.01,"share_smoothing":0.02,"share_target":-0.2},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":0.0001,"clip_ratio":0.2,"epochs":4,"batch_size":64,"rollout_episodes":16,"value_loss_weight":0.5,"entropy_weight":0.03,"max_grad_norm":0.5}}` | `[]` |
| `ppo_restnet_spliced_shaped.yaml` | `{"save_path":"runs/ppo_restnet_spliced_shaped","num_episodes":6000,"checkpoint_interval":500,"model_kwargs":{"architecture":"restnet","channels":32,"blocks":2,"layers":1,"attention_heads":4},"environment_kwargs":{"random_opening_stones":8},"opponent_kwargs":{"type":"tactical","rate":0.5,"move_share":0.1,"max_move_share":1.0,"share_gain":0.01,"share_smoothing":0.02,"share_target":-0.2,"share_floor":0.9,"share_floor_episodes":5500},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":0.0001,"clip_ratio":0.2,"epochs":4,"batch_size":64,"rollout_episodes":16,"value_loss_weight":0.5,"entropy_weight":0.03,"max_grad_norm":0.5},"shaping_kwargs":{"scale":0.5}}` | `[]` |
| `ppo_restnet_tactical.yaml` | `{"save_path":"runs/ppo_restnet_tactical","num_episodes":6000,"checkpoint_interval":500,"model_kwargs":{"architecture":"restnet","channels":32,"blocks":2,"layers":1,"attention_heads":4},"environment_kwargs":{"random_opening_stones":8},"opponent_kwargs":{"type":"tactical","rate":0.5,"mistake_rate":0.25},"learner_kwargs":{"discount":0.99,"trace_lambda":0.95,"learning_rate":0.0001,"clip_ratio":0.2,"epochs":4,"batch_size":64,"rollout_episodes":16,"value_loss_weight":0.5,"entropy_weight":0.03,"max_grad_norm":0.5}}` | `[]` |

## Legacy pretraining baseline

```yaml
save_path: runs/pretrained/ppo_resnet.pt
algorithm: ppo
games: 500
validation_games: 50
epochs: 8
batch_size: 256
learning_rate: 0.001
max_noise: 0.5
random_opening_stones: 8
seed: 543
model_kwargs:
  architecture: resnet
  channels: 32
  blocks: 2
```

| Former config | Overrides |
| --- | --- |
| `ppo_resnet.yaml` | `{}` |
| `ppo_resnet_deep.yaml` | `{"save_path":"runs/pretrained/ppo_resnet_deep.pt","games":600,"model_kwargs":{"architecture":"resnet","channels":64,"blocks":6}}` |
| `ppo_restnet.yaml` | `{"save_path":"runs/pretrained/ppo_restnet.pt","model_kwargs":{"architecture":"restnet","channels":32,"blocks":2,"layers":1,"attention_heads":4}}` |
| `ppo_restnet_deep.yaml` | `{"save_path":"runs/pretrained/ppo_restnet_deep.pt","games":600,"model_kwargs":{"architecture":"restnet","channels":64,"blocks":6,"layers":2,"attention_heads":4}}` |
