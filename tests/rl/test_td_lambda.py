# builtin
from copy import deepcopy

# external
import pytest
import torch
from torch import nn

# internal
from src.rl.experience import LearningTransition
from src.rl.learn import TDLambda
from src.rl.models import Prediction


class FeatureValue(nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(3, dtype=dtype))

    def forward(self, observations):
        return Prediction(values=observations @ self.weights)


def sample(index=0, *, player=1, feature=0, next_feature=1, reward=0.0,
           terminated=False, truncated=False, decision_steps=1, dtype=torch.float32):
    basis = torch.eye(3, dtype=dtype)
    return LearningTransition(
        observation=basis[feature:feature + 1], action_index=0, reward=reward,
        next_observation=basis[next_feature:next_feature + 1],
        terminated=terminated, truncated=truncated, trajectory_id=(1, player),
        decision_index=index, legal_mask=torch.tensor([True]), decision_steps=decision_steps,
    )


@pytest.mark.parametrize("trace_lambda", [0.0, 0.8, 1.0])
def test_terminal_credit_matches_analytical_lambda_returns(trace_lambda):
    model = FeatureValue()
    learner = TDLambda(model, discount=0.9, trace_lambda=trace_lambda, learning_rate=0.1)
    learner.update(sample(feature=0, next_feature=1))
    learner.update(sample(1, feature=1, next_feature=2))
    learner.update(sample(2, feature=2, reward=1, terminated=True))
    decay = 0.9 * trace_lambda
    torch.testing.assert_close(model.weights, 0.1 * torch.tensor([decay ** 2, decay, 1.0]))
    assert learner._traces == learner._trace_decays == {}


def test_interleaved_players_do_not_share_or_decay_each_others_traces():
    model = FeatureValue()
    learner = TDLambda(model, discount=1, trace_lambda=0.5, learning_rate=0.1)
    learner.update(sample(player=1, feature=0))
    first_trace = learner._traces[(1, 1)][0].clone()
    learner.update(sample(1, player=2, feature=1, reward=1, terminated=True))
    torch.testing.assert_close(learner._traces[(1, 1)][0], first_trace)
    assert (1, 2) not in learner._traces
    learner.update(sample(2, player=1, feature=0, reward=1, terminated=True))
    torch.testing.assert_close(model.weights, torch.tensor([0.15, 0.1, 0.0]))


def test_repeated_same_player_decisions_accumulate_a_trace():
    learner = TDLambda(FeatureValue(), discount=1, trace_lambda=0.5)
    learner.update(sample())
    learner.update(sample(1))
    torch.testing.assert_close(learner._traces[(1, 1)][0], torch.tensor([1.5, 0, 0]))


def test_trace_decay_uses_elapsed_previous_player_decisions():
    learner = TDLambda(FeatureValue(), discount=1, trace_lambda=0.5)
    learner.update(sample(decision_steps=2))
    learner.update(sample(1, feature=1))
    torch.testing.assert_close(learner._traces[(1, 1)][0], torch.tensor([0.25, 1, 0]))


def test_duplicate_record_does_not_advance_trace_or_parameters():
    learner = TDLambda(FeatureValue())
    transition = sample(reward=1)
    learner.update(transition)
    weights = learner.model.weights.detach().clone()
    trace = learner._traces[(1, 1)][0].clone()
    assert learner.update(transition) == {"updated": 0.0}
    torch.testing.assert_close(learner.model.weights, weights, rtol=0, atol=0)
    torch.testing.assert_close(learner._traces[(1, 1)][0], trace, rtol=0, atol=0)


@pytest.mark.parametrize("bootstrap,expected", [(True, [0.04, 0.1, 2.0]), (False, [0, 0, 2.0])])
def test_truncation_bootstraps_as_configured_then_clears_trace(bootstrap, expected):
    model = FeatureValue()
    with torch.no_grad():
        model.weights[2] = 2
    learner = TDLambda(model, discount=0.5, trace_lambda=0.8, learning_rate=0.1,
                       bootstrap_on_truncation=bootstrap)
    learner.update(sample())
    learner.update(sample(1, feature=1, next_feature=2, truncated=True))
    torch.testing.assert_close(model.weights, torch.tensor(expected, dtype=torch.float32))
    assert learner._traces == learner._trace_decays == {}


def test_reset_and_explicit_end_clear_only_the_intended_temporal_state():
    learner = TDLambda(FeatureValue())
    learner.update(sample(player=1))
    learner.update(sample(1, player=2))
    learner.end_trajectory((1, 1))
    assert set(learner._traces) == {(1, 2)}
    learner.reset()
    assert learner._traces == learner._trace_decays == {}
    learner.update(sample())
    torch.testing.assert_close(learner._traces[(1, 1)][0], torch.tensor([1.0, 0, 0]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_active_traces_roundtrip_without_retaining_graphs(tmp_path, dtype):
    learner = TDLambda(FeatureValue(dtype), discount=0.7, trace_lambda=0.6)
    learner.update(sample(dtype=dtype))
    learner.update(sample(1, player=2, feature=1, dtype=dtype))
    checkpoint = tmp_path / "learner.pt"
    torch.save(learner.state_dict(), checkpoint)
    restored = TDLambda(FeatureValue(dtype), trace_lambda=0)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    assert restored.trace_lambda == 0.6
    for traces in restored._traces.values():
        assert all(trace.grad_fn is None and not trace.requires_grad for trace in traces)
    transition = sample(2, feature=1, reward=1, terminated=True, dtype=dtype)
    assert restored.update(transition) == learner.update(transition)
    torch.testing.assert_close(restored.model.weights, learner.model.weights, rtol=0, atol=0)
    assert set(restored._traces) == {(1, 2)}


def test_loaded_trace_dtype_follows_the_model():
    learner = TDLambda(FeatureValue())
    learner.update(sample())
    restored = TDLambda(FeatureValue(torch.float64))
    restored.load_state_dict(deepcopy(learner.state_dict()))
    assert restored._traces[(1, 1)][0].dtype == torch.float64


@pytest.mark.parametrize("trace_lambda", [-0.1, 1.1, float("nan")])
def test_invalid_lambda_rejected(trace_lambda):
    with pytest.raises(ValueError, match="trace_lambda"):
        TDLambda(FeatureValue(), trace_lambda=trace_lambda)


@pytest.mark.parametrize("optimizer_kind,options", [
    (torch.optim.Adam, {}), (torch.optim.SGD, {"momentum": 0.9}),
    (torch.optim.SGD, {"weight_decay": 0.1}), (torch.optim.SGD, {"maximize": True}),
])
def test_nonstandard_optimizer_does_not_silently_change_td_lambda(optimizer_kind, options):
    model = FeatureValue()
    optimizer = optimizer_kind(model.parameters(), lr=0.1, **options)
    with pytest.raises(ValueError, match="plain SGD"):
        TDLambda(model, optimizer=optimizer)
