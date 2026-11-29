# builtin
from copy import deepcopy
from dataclasses import replace
import math

# external
import pytest
import torch
from torch import nn

# internal
from src.rl.experience import SearchBatch
from src.rl.learn import SearchBatchLearner
from src.rl.models import Prediction


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([
            [math.log(3), 0.0, 1000.0], [0.0, 1000.0, 0.0],
        ], dtype=torch.float64))
        self.values = nn.Parameter(torch.tensor([0.5, -0.25], dtype=torch.float64))

    def forward(self, observations):
        return Prediction(policy_logits=observations @ self.logits, values=observations @ self.values)


def batch():
    return SearchBatch(
        observations=torch.eye(2, dtype=torch.float64),
        legal_masks=torch.tensor([[True, True, False], [True, False, True]]),
        policy_targets=torch.tensor([[0.25, 0.75, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64),
        outcomes=torch.tensor([1.0, -1.0], dtype=torch.float64),
    )


def test_masked_batch_losses_and_sgd_updates_match_analytical_values():
    model = TinyModel()
    learner = SearchBatchLearner(
        model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1), value_loss_weight=2.0,
    )
    before = model.logits.detach().clone()
    metrics = learner.update(batch())
    policy_loss = (-0.25 * math.log(0.75) - 0.75 * math.log(0.25) + math.log(2)) / 2
    assert metrics['policy_loss'] == pytest.approx(policy_loss)
    assert metrics['value_loss'] == pytest.approx((0.5 ** 2 + 0.75 ** 2) / 2)
    assert metrics['loss'] == pytest.approx(policy_loss + 0.8125)
    expected = before + torch.tensor([[-0.025, 0.025, 0.0], [-0.025, 0.0, 0.025]], dtype=torch.float64)
    torch.testing.assert_close(model.logits, expected)
    torch.testing.assert_close(model.values, torch.tensor([0.6, -0.4], dtype=torch.float64))
    assert all(math.isfinite(value) for value in metrics.values())
    assert learner.updates == 1


def test_one_legal_action_has_zero_policy_loss_and_finite_gradients():
    model = TinyModel()
    data = replace(
        batch(),
        legal_masks=torch.tensor([[True, False, False], [False, False, True]]),
        policy_targets=torch.tensor([[1, 0, 0], [0, 0, 1]], dtype=torch.float64),
    )
    before = model.logits.detach().clone()
    learner = SearchBatchLearner(model, weight_decay=0)
    metrics = learner.update(data)
    assert metrics['policy_loss'] == 0.0
    assert metrics['policy_entropy'] == 0.0
    torch.testing.assert_close(model.logits, before, rtol=0, atol=0)
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_targets_are_detached_and_repeated_batches_are_trainable():
    model = TinyModel()
    data = batch()
    data.policy_targets.requires_grad_()
    data.outcomes.requires_grad_()
    learner = SearchBatchLearner(model)
    learner.update(data)
    learner.update(data)
    assert learner.updates == 2
    assert data.policy_targets.grad is None
    assert data.outcomes.grad is None


def test_gradient_clipping_bounds_the_actual_sgd_step():
    model = TinyModel()
    before = torch.cat([parameter.detach().flatten().clone() for parameter in model.parameters()])
    learner = SearchBatchLearner(
        model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1), max_grad_norm=0.1,
    )
    metrics = learner.update(batch())
    after = torch.cat([parameter.detach().flatten() for parameter in model.parameters()])
    assert metrics['gradient_norm'] > 0.1
    assert torch.linalg.vector_norm(after - before).item() == pytest.approx(0.01, rel=1e-5)


def test_adam_checkpoint_continuation_matches_uninterrupted_updates():
    learner = SearchBatchLearner(TinyModel(), value_loss_weight=2.0, max_grad_norm=0.5)
    learner.update(batch())
    saved = deepcopy(learner.state_dict())
    restored = SearchBatchLearner(TinyModel(), learning_rate=0.2)
    restored.load_state_dict(saved)
    assert restored.update(batch()) == learner.update(batch())
    assert restored.updates == learner.updates == 2
    for actual, expected in zip(restored.model.parameters(), learner.model.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_small_fixed_dataset_can_be_learned():
    model = TinyModel()
    model.eval()
    data = replace(batch(), policy_targets=torch.tensor([[1, 0, 0], [0, 0, 1]], dtype=torch.float64))
    learner = SearchBatchLearner(model, learning_rate=0.05, weight_decay=0)
    for _ in range(120):
        metrics = learner.update(data)
    assert model.training
    assert metrics['policy_loss'] < 0.02
    assert metrics['value_loss'] < 0.0001


@pytest.mark.parametrize('failure', [
    'empty', 'no_legal_actions', 'mask_dtype', 'policy_shape', 'outcome_shape',
    'illegal_mass', 'negative', 'unnormalized', 'nan', 'outcome_range', 'dtype',
])
def test_malformed_batches_are_rejected_before_optimizer_updates(failure):
    data = batch()
    changes = {
        'empty': {'observations': data.observations[:0]},
        'no_legal_actions': {'legal_masks': torch.zeros_like(data.legal_masks)},
        'mask_dtype': {'legal_masks': data.legal_masks.float()},
        'policy_shape': {'policy_targets': data.policy_targets[:, :1]},
        'outcome_shape': {'outcomes': data.outcomes[:, None]},
        'illegal_mass': {'policy_targets': torch.tensor([[0, 0, 1], [0, 0, 1]], dtype=torch.float64)},
        'negative': {'policy_targets': torch.tensor([[-1, 2, 0], [0, 0, 1]], dtype=torch.float64)},
        'unnormalized': {'policy_targets': data.policy_targets / 2},
        'nan': {'outcomes': torch.tensor([float('nan'), 0], dtype=torch.float64)},
        'outcome_range': {'outcomes': data.outcomes * 2},
        'dtype': {'observations': data.observations.float()},
    }
    learner = SearchBatchLearner(TinyModel())
    before = deepcopy(learner.model.state_dict())
    with pytest.raises(ValueError):
        learner.update(replace(data, **changes[failure]))
    assert learner.updates == 0
    for name, value in learner.model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize('options', [
    {'learning_rate': 0}, {'weight_decay': -1}, {'value_loss_weight': float('nan')},
    {'max_grad_norm': 0},
])
def test_invalid_optimizer_settings_are_rejected(options):
    with pytest.raises(ValueError):
        SearchBatchLearner(TinyModel(), **options)


def test_optimizer_must_own_this_models_parameters():
    with pytest.raises(ValueError, match='own'):
        SearchBatchLearner(TinyModel(), optimizer=torch.optim.SGD(TinyModel().parameters(), lr=0.1))
