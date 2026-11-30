# builtin
from copy import deepcopy
from dataclasses import replace

# external
import pytest
import torch

# internal
from src.game.constants import MODEL_IN_DIM, POLICY_OUT_DIM
from src.game.models import build_model
from src.rl.experience import LearningTransition
from src.rl.learn import DQN


@pytest.mark.parametrize("family", ["cnn", "feedforward", "resnet"])
def test_deep_dqn_updates_online_then_synchronizes_independent_target(family):
    model = build_model("dqn", family)
    learner = DQN(
        model, batch_size=1, warmup_transitions=1, buffer_capacity=4,
        update_every=1, target_update_interval=2, seed=5,
    )
    before = deepcopy(model.state_dict())
    online = list(model.parameters())
    target = list(learner.target_model.parameters())
    assert not {p.data_ptr() for p in online} & {p.data_ptr() for p in target}
    assert all(not p.requires_grad for p in target)
    assert not learner.target_model.training
    optimized = [p for group in learner.optimizer.param_groups for p in group["params"]]
    assert set(map(id, optimized)) == set(map(id, online))
    transition = LearningTransition(
        observation=torch.randn(1, MODEL_IN_DIM), action_index=0, reward=2.0,
        next_observation=torch.zeros(1, MODEL_IN_DIM), terminated=True, truncated=False,
        trajectory_id=(1, 1), decision_index=0,
        legal_mask=torch.ones(POLICY_OUT_DIM, dtype=torch.bool),
        next_legal_mask=torch.zeros(POLICY_OUT_DIM, dtype=torch.bool),
    )
    assert learner.update(transition)["updated"] == 1
    assert any(not torch.equal(value, before[name]) for name, value in model.state_dict().items())
    for name, value in learner.target_model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert all(p.grad is None for p in target)
    assert learner.update(replace(transition, trajectory_id=(2, 1)))["updated"] == 1
    for name, value in learner.target_model.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
    assert not learner.target_model.training
