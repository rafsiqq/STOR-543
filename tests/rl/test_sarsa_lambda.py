# builtin
from dataclasses import replace

# external
import pytest
import torch
from torch import nn

# internal
from src.rl.experience import LearningTransition
from src.rl.learn import OneStepSARSA, SARSALambda
from src.rl.models import Prediction


class FeatureQ(nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(3, 2, dtype=dtype))

    def forward(self, observations):
        return Prediction(action_values=observations @ self.weights)


def sample(index=0, *, player=1, feature=0, action=0, next_feature=1,
           next_action=0, reward=0.0, terminated=False, truncated=False,
           decision_steps=1, dtype=torch.float32):
    basis = torch.eye(3, dtype=dtype)
    return LearningTransition(
        observation=basis[feature:feature + 1], action_index=action, reward=reward,
        next_observation=basis[next_feature:next_feature + 1],
        terminated=terminated, truncated=truncated, trajectory_id=(1, player),
        decision_index=index, legal_mask=torch.tensor([True, True]),
        next_action_index=next_action, decision_steps=decision_steps,
    )


@pytest.mark.parametrize("trace_lambda", [0.0, 0.8, 1.0])
def test_terminal_credit_follows_state_action_traces(trace_lambda):
    model = FeatureQ()
    learner = SARSALambda(model, discount=0.9, trace_lambda=trace_lambda, learning_rate=0.1)
    learner.update(sample(next_action=1))
    learner.update(sample(1, feature=1, action=1, next_feature=2))
    learner.update(sample(2, feature=2, reward=1, terminated=True, next_action=None))
    decay = 0.9 * trace_lambda
    expected = torch.tensor([[0.1 * decay ** 2, 0], [0, 0.1 * decay], [0.1, 0]])
    torch.testing.assert_close(model.weights, expected)
    assert learner._traces == learner._trace_decays == {}


def test_bootstrap_uses_executed_action_not_greedy_action_and_keeps_traces():
    model = FeatureQ()
    with torch.no_grad():
        model.weights[1] = torch.tensor([2.0, 100.0])
    learner = SARSALambda(model, discount=0.5, trace_lambda=0.8, learning_rate=0.1)
    metrics = learner.update(sample(reward=1, next_action=0))
    assert metrics["target"] == 2.0
    torch.testing.assert_close(model.weights[0], torch.tensor([0.2, 0]))
    torch.testing.assert_close(model.weights[1], torch.tensor([2.0, 100.0]))
    learner.update(sample(1, feature=1, reward=3, terminated=True, next_action=None))
    torch.testing.assert_close(model.weights[0], torch.tensor([0.24, 0]))
    torch.testing.assert_close(model.weights[1], torch.tensor([2.1, 100.0]))


def test_waiting_for_next_action_does_not_decay_existing_trace():
    learner = SARSALambda(FeatureQ(), discount=0.9, trace_lambda=0.8)
    learner.update(sample())
    trace = learner._traces[(1, 1)][0].clone()
    pending = sample(1, feature=1, action=1, next_feature=2, next_action=None)
    assert learner.update(pending)["waiting_for_next_action"] == 1
    torch.testing.assert_close(learner._traces[(1, 1)][0], trace, rtol=0, atol=0)
    assert learner.update(replace(pending, next_action_index=0))["updated"] == 1
    torch.testing.assert_close(learner._traces[(1, 1)][0], torch.tensor([[0.72, 0], [0, 1], [0, 0]]))


def test_interleaved_players_have_independent_state_action_traces():
    model = FeatureQ()
    learner = SARSALambda(model, discount=1, trace_lambda=0.5, learning_rate=0.1)
    learner.update(sample(player=1))
    trace = learner._traces[(1, 1)][0].clone()
    learner.update(sample(1, player=2, action=1, reward=1, terminated=True, next_action=None))
    assert (1, 2) not in learner._traces
    torch.testing.assert_close(learner._traces[(1, 1)][0], trace, rtol=0, atol=0)
    learner.update(sample(2, player=1, feature=1, reward=1, terminated=True, next_action=None))
    torch.testing.assert_close(model.weights, torch.tensor([[0.05, 0.1], [0.1, 0], [0, 0]]))


def test_lambda_zero_matches_one_step_sarsa():
    traced = SARSALambda(FeatureQ(), discount=0.8, trace_lambda=0, learning_rate=0.1)
    one_step = OneStepSARSA(FeatureQ(), discount=0.8, learning_rate=0.1)
    transitions = [sample(reward=1, next_action=1),
                   sample(1, feature=1, action=1, reward=-0.5, next_feature=0),
                   sample(2, reward=2, terminated=True, next_action=None)]
    for transition in transitions:
        traced.update(transition)
        one_step.update(transition)
        torch.testing.assert_close(traced.model.weights, one_step.model.weights, rtol=0, atol=0)


def test_trace_decay_uses_previous_player_decision_interval():
    learner = SARSALambda(FeatureQ(), discount=1, trace_lambda=0.5)
    learner.update(sample(decision_steps=2))
    learner.update(sample(1, feature=1, action=1))
    torch.testing.assert_close(learner._traces[(1, 1)][0], torch.tensor([[0.25, 0], [0, 1], [0, 0]]))


def test_duplicate_updates_and_reset_preserve_trace_lifecycle():
    learner = SARSALambda(FeatureQ())
    transition = sample(reward=1)
    learner.update(transition)
    before = learner._traces[(1, 1)][0].clone()
    weights = learner.model.weights.detach().clone()
    assert learner.update(transition) == {"updated": 0.0}
    torch.testing.assert_close(learner._traces[(1, 1)][0], before, rtol=0, atol=0)
    torch.testing.assert_close(learner.model.weights, weights, rtol=0, atol=0)
    learner.reset()
    assert learner._traces == learner._trace_decays == {}
    assert learner.update(transition)["updated"] == 1
    torch.testing.assert_close(learner._traces[(1, 1)][0], before, rtol=0, atol=0)


@pytest.mark.parametrize("bootstrap", [True, False])
def test_truncation_requires_an_explicit_bootstrap_action_or_disabling_bootstrap(bootstrap):
    learner = SARSALambda(FeatureQ(), bootstrap_on_truncation=bootstrap)
    learner.update(sample())
    truncated = sample(1, feature=1, next_action=None, truncated=True, reward=1)
    if bootstrap:
        with pytest.raises(ValueError, match="next action"):
            learner.update(truncated)
        assert (1, 1) in learner._traces
        truncated = replace(truncated, next_action_index=1)
    learner.update(truncated)
    assert learner._traces == learner._trace_decays == {}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_active_trace_checkpoint_continues_exactly(tmp_path, dtype):
    learner = SARSALambda(FeatureQ(dtype), discount=0.8, trace_lambda=0.7)
    learner.update(sample(dtype=dtype))
    learner.update(sample(1, player=2, action=1, dtype=dtype))
    path = tmp_path / "sarsa_lambda.pt"
    torch.save(learner.state_dict(), path)
    restored = SARSALambda(FeatureQ(dtype), trace_lambda=0)
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert restored.trace_lambda == 0.7
    for traces in restored._traces.values():
        assert all(not trace.requires_grad and trace.grad_fn is None for trace in traces)
    transition = sample(2, feature=1, reward=1, terminated=True, next_action=None, dtype=dtype)
    assert restored.update(transition) == learner.update(transition)
    torch.testing.assert_close(restored.model.weights, learner.model.weights, rtol=0, atol=0)
    assert set(restored._traces) == {(1, 2)}
