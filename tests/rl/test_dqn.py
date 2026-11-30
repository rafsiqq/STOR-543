# builtin
from copy import deepcopy
from dataclasses import replace

# external
import pytest
import torch
from torch import nn

# internal
from src.rl.experience import LearningTransition
from src.rl.learn import DQN
from src.rl.models import Prediction


class TinyQModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))

    def forward(self, observations):
        return Prediction(action_values=self.q.unsqueeze(0).expand(observations.shape[0], -1))


def sample(**kwargs):
    transition = LearningTransition(
        observation=torch.ones(1, 1),
        action_index=0,
        reward=0.0,
        next_observation=torch.ones(1, 1),
        terminated=False,
        truncated=False,
        trajectory_id=(1, 1),
        decision_index=0,
        legal_mask=torch.tensor([True, True, True]),
        next_legal_mask=torch.tensor([True, True, True]),
    )
    return replace(transition, **kwargs)


def learner(**kwargs):
    return DQN(
        TinyQModel(),
        discount=0.5,
        batch_size=1,
        warmup_transitions=1,
        buffer_capacity=4,
        update_every=1,
        target_update_interval=20,
        **kwargs,
    )


def test_dqn_hand_computed_target_and_optimizer_update():
    model = TinyQModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    algorithm = DQN(
        model, discount=0.5, batch_size=1, warmup_transitions=1, buffer_capacity=4,
        update_every=1, target_update_interval=20, optimizer=optimizer, seed=3,
    )
    metrics = algorithm.update(sample(reward=0.5, next_legal_mask=torch.tensor([True, False, True])))
    assert metrics["target"] == 2.0
    torch.testing.assert_close(model.q, torch.tensor([1.1, 2.0, 3.0]))
    assert {id(parameter) for group in optimizer.param_groups for parameter in group["params"]} == {
        id(parameter) for parameter in model.parameters()
    }


def test_dqn_masks_illegal_next_actions():
    model = TinyQModel()
    algorithm = DQN(
        model, discount=0.5, batch_size=1, warmup_transitions=1, buffer_capacity=2,
        update_every=1, target_update_interval=20, optimizer=torch.optim.SGD(model.parameters(), lr=0),
    )
    metrics = algorithm.update(sample(next_legal_mask=torch.tensor([True, True, False])))
    assert metrics["target"] == 1.0


def test_dqn_terminal_mask_does_not_create_nonfinite_target():
    algorithm = learner()
    metrics = algorithm.update(sample(
        reward=-1.0, terminated=True, next_legal_mask=torch.tensor([False, False, False])
    ))
    assert metrics["target"] == -1.0
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
               for parameter in algorithm.model.parameters())


@pytest.mark.parametrize(
    "double_q,mask,expected",
    [
        (False, [True, True, True], 5.0),
        (True, [True, True, True], 2.0),
        (True, [True, True, False], 0.0),
    ],
)
def test_dqn_target_selection(double_q, mask, expected):
    algorithm = learner(double_q=double_q)
    with torch.no_grad():
        algorithm.target_model.q.copy_(torch.tensor([10.0, 0.0, 4.0]))
    metrics = algorithm.update(sample(next_legal_mask=torch.tensor(mask)))
    assert metrics["target"] == expected


def test_double_dqn_terminal_targets_are_finite_with_empty_legal_mask():
    algorithm = learner(double_q=True)
    metrics = algorithm.update(sample(
        reward=-1.0,
        terminated=True,
        next_legal_mask=torch.tensor([False, False, False]),
    ))
    assert metrics["target"] == -1.0
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in algorithm.model.parameters()
    )


def test_dqn_clamps_targets_and_reports_clamped_fraction():
    algorithm = learner(target_clip=1.0)
    with torch.no_grad():
        algorithm.target_model.q.copy_(torch.tensor([10.0, 0.0, 4.0]))
    metrics = algorithm.update(sample(reward=1.0))
    assert metrics["target"] == 1.0
    assert metrics["target_clamped"] == 1.0


@pytest.mark.parametrize("target_clip", [0.0, -1.0, float("nan"), float("inf"), True])
def test_dqn_rejects_invalid_target_clip(target_clip):
    with pytest.raises(ValueError, match="target_clip"):
        DQN(TinyQModel(), target_clip=target_clip)


@pytest.mark.parametrize("double_q", [1, "true", None])
def test_dqn_rejects_non_boolean_double_q(double_q):
    with pytest.raises(ValueError, match="double_q"):
        DQN(TinyQModel(), double_q=double_q)


def test_dqn_algorithm_options_round_trip_and_default_legacy_state():
    algorithm = learner(double_q=True, target_clip=1.0)
    state = deepcopy(algorithm.state_dict())
    restored = learner(double_q=True, target_clip=1.0)
    restored.load_state_dict(state)
    assert restored.double_q is True
    assert restored.target_clip == 1.0

    legacy = deepcopy(learner().state_dict())
    legacy.pop("double_q")
    legacy.pop("target_clip")
    learner().load_state_dict(legacy)


@pytest.mark.parametrize(
    "options,match",
    [
        ({"double_q": True}, "Double DQN"),
        ({"target_clip": 1.0}, "target_clip"),
    ],
)
def test_dqn_rejects_resume_with_different_algorithm_options(options, match):
    state = learner(**options).state_dict()
    with pytest.raises(ValueError, match=match):
        learner().load_state_dict(state)


@pytest.mark.parametrize("bootstrap,target", [(True, 1.5), (False, 0.0)])
def test_dqn_truncation_respects_bootstrap_setting(bootstrap, target):
    algorithm = learner(bootstrap_on_truncation=bootstrap)
    metrics = algorithm.update(sample(truncated=True))
    assert metrics["target"] == target


def test_dqn_requires_a_nonempty_next_mask_when_bootstrapping():
    algorithm = learner()
    with pytest.raises(ValueError, match="next legal mask"):
        algorithm.update(sample(next_legal_mask=torch.tensor([False, False, False])))
    with pytest.raises(ValueError, match="next legal mask"):
        algorithm.update(sample(next_legal_mask=None))


def test_dqn_rejects_bad_next_mask_shape():
    algorithm = learner()
    with pytest.raises(ValueError, match="next legal mask"):
        algorithm.update(sample(next_legal_mask=torch.tensor([True, False])))


def test_dqn_deduplicates_transitions_and_waits_until_warmup():
    model = TinyQModel()
    algorithm = DQN(
        model, batch_size=2, warmup_transitions=3, buffer_capacity=5,
        update_every=2, optimizer=torch.optim.SGD(model.parameters(), lr=0),
    )
    for index in range(2):
        assert algorithm.update(sample(decision_index=index))["updated"] == 0
    assert algorithm.update(sample(decision_index=1)) == {"updated": 0.0}
    assert algorithm.update(sample(decision_index=2))["updated"] == 1
    assert algorithm._gradient_steps == 1
    assert len(algorithm.replay) == 3
    assert algorithm.update(sample(decision_index=3))["updated"] == 0
    assert algorithm.update(sample(decision_index=4))["updated"] == 1
    assert algorithm._gradient_steps == 2


def test_dqn_target_syncs_only_at_the_configured_gradient_step():
    model = TinyQModel()
    algorithm = DQN(
        model, batch_size=1, warmup_transitions=1, buffer_capacity=4,
        update_every=1, target_update_interval=2,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
    )
    initial_target = algorithm.target_model.q.detach().clone()
    assert not algorithm.target_model.q.requires_grad
    algorithm.update(sample(decision_index=0))
    torch.testing.assert_close(algorithm.target_model.q, initial_target)
    algorithm.update(sample(decision_index=1))
    torch.testing.assert_close(algorithm.target_model.q, model.q)


def test_dqn_reset_keeps_replay_and_restores_exact_sampling_state():
    model = TinyQModel()
    algorithm = DQN(
        model, batch_size=1, warmup_transitions=1, buffer_capacity=8,
        update_every=20, target_update_interval=3, seed=5,
    )
    for index in range(5):
        algorithm.update(sample(decision_index=index, reward=float(index)))
    state = deepcopy(algorithm.state_dict())
    expected_batch = algorithm.replay.sample(4, algorithm.sampler)

    restored_model = TinyQModel()
    restored = DQN(
        restored_model, batch_size=1, warmup_transitions=1, buffer_capacity=8,
        update_every=20, target_update_interval=3, seed=99,
    )
    restored.load_state_dict(state)
    actual_batch = restored.replay.sample(4, restored.sampler)
    for field in expected_batch:
        assert torch.equal(expected_batch[field], actual_batch[field])
    restored.reset()
    assert len(restored.replay) == 5


@pytest.mark.parametrize("field", ["stored", "gradient_steps"])
def test_dqn_invalid_checkpoint_counter_does_not_mutate_replay_or_weights(field):
    algorithm = DQN(
        TinyQModel(), batch_size=1, warmup_transitions=1, buffer_capacity=4
    )
    algorithm.update(sample())
    checkpoint = deepcopy(algorithm.state_dict())
    checkpoint[field] = -1
    before_model = deepcopy(algorithm.model.state_dict())
    before_replay = deepcopy(algorithm.replay.state_dict())
    with pytest.raises(ValueError, match=field):
        algorithm.load_state_dict(checkpoint)
    for name, value in algorithm.model.state_dict().items():
        assert torch.equal(value, before_model[name])
    assert len(algorithm.replay) == before_replay["size"]


@pytest.mark.parametrize("options", [
    {"batch_size": 0},
    {"batch_size": 3, "warmup_transitions": 2},
    {"batch_size": 1, "warmup_transitions": 5, "buffer_capacity": 4},
    {"update_every": True},
])
def test_dqn_rejects_invalid_hyperparameters(options):
    with pytest.raises(ValueError):
        DQN(TinyQModel(), **options)


def test_dqn_load_rejects_capacity_mismatch():
    first = DQN(TinyQModel(), batch_size=1, warmup_transitions=1, buffer_capacity=3)
    with pytest.raises(ValueError, match="capacity"):
        DQN(TinyQModel(), batch_size=1, warmup_transitions=1, buffer_capacity=4).load_state_dict(
            first.state_dict()
        )
