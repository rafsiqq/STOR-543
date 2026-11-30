# builtin
from dataclasses import replace
from math import exp, log

# external
import pytest
import torch
from torch import nn

# internal
from src.rl.agent.selection import KLENTSampling
from src.rl.agent.selection.klent import improved_log_policy
from src.rl.experience import LearningTransition
from src.rl.learn import KLENT
from src.rl.models import Prediction


LOGITS = [0.0, 1.0, 2.0]
Q_VALUES = [0.5, -0.5, 1.0]


class TinyPolicyQModel(nn.Module):
    def __init__(self, logits=LOGITS, q_values=Q_VALUES):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor(logits))
        self.q = nn.Parameter(torch.tensor(q_values))

    def forward(self, observations):
        batch = observations.shape[0]
        return Prediction(
            policy_logits=self.logits.unsqueeze(0).expand(batch, -1),
            action_values=self.q.unsqueeze(0).expand(batch, -1),
        )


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


def learner(model=None, **kwargs):
    options = {"alpha": 0.03, "beta": 0.1, "buffer_size": 1000, "batch_size": 1000, "seed": 3}
    return KLENT(model if model is not None else TinyPolicyQModel(), **(options | kwargs))


def expected_policy(logits, q_values, legal, alpha, beta):
    prior_total = sum(exp(logit) for logit, keep in zip(logits, legal) if keep)
    weights = [
        exp((q + beta * (logit - log(prior_total))) / (alpha + beta)) if keep else 0.0
        for logit, q, keep in zip(logits, q_values, legal)
    ]
    return [weight / sum(weights) for weight in weights]


def expected_state_value(alpha=0.03, beta=0.1):
    policy = expected_policy(LOGITS, Q_VALUES, [True] * 3, alpha, beta)
    return sum(p * q for p, q in zip(policy, Q_VALUES))


def eq4_lambda_returns(rewards, values, discount, lam, bootstrap_last):
    horizon = len(rewards)
    returns = []
    for t in range(horizon):
        def n_step(n):
            total = sum(discount ** k * rewards[t + k] for k in range(n))
            if t + n < horizon or bootstrap_last:
                total += discount ** n * values[t + n - 1]
            return total
        remaining = horizon - t
        returns.append(
            (1 - lam) * sum(lam ** (n - 1) * n_step(n) for n in range(1, remaining))
            + lam ** (remaining - 1) * n_step(remaining)
        )
    return returns


def run_trajectory(algorithm, rewards, *, trajectory_id=(1, 1), truncated=False):
    metrics = []
    for index, reward in enumerate(rewards):
        last = index == len(rewards) - 1
        metrics.append(algorithm.update(sample(
            reward=reward, trajectory_id=trajectory_id, decision_index=index,
            terminated=last and not truncated, truncated=last and truncated,
            next_legal_mask=torch.zeros(3, dtype=torch.bool) if last and not truncated else torch.ones(3, dtype=torch.bool),
        )))
    return metrics


def buffered(algorithm, name):
    return torch.cat(algorithm._buffer[name])


@pytest.mark.parametrize("legal", [[True, True, False], [True, True, True], [False, True, True]])
@pytest.mark.parametrize("alpha,beta", [(0.03, 0.1), (1.0, 0.0), (0.0, 0.5), (0.3, 0.3)])
def test_improved_policy_matches_closed_form(legal, alpha, beta):
    mask = torch.tensor(legal)
    result = improved_log_policy(
        torch.tensor([LOGITS]), torch.tensor([Q_VALUES]), mask, alpha, beta
    ).exp()[0]
    torch.testing.assert_close(result, torch.tensor(expected_policy(LOGITS, Q_VALUES, legal, alpha, beta)))
    assert result[~mask].eq(0).all()


def test_entropy_only_improved_policy_ignores_the_policy_network():
    mask = torch.ones(3, dtype=torch.bool)
    first = improved_log_policy(torch.tensor([[5.0, -5.0, 0.0]]), torch.tensor([Q_VALUES]), mask, 0.5, 0.0)
    second = improved_log_policy(torch.tensor([[0.0, 0.0, 9.0]]), torch.tensor([Q_VALUES]), mask, 0.5, 0.0)
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(first.exp(), (torch.tensor([Q_VALUES]) / 0.5).softmax(dim=-1))


def test_kl_only_improved_policy_reweights_the_prior():
    mask = torch.ones(3, dtype=torch.bool)
    prior = torch.tensor([LOGITS]).softmax(dim=-1)
    weighted = prior * (torch.tensor([Q_VALUES]) / 0.2).exp()
    result = improved_log_policy(torch.tensor([LOGITS]), torch.tensor([Q_VALUES]), mask, 0.0, 0.2).exp()
    torch.testing.assert_close(result, weighted / weighted.sum())


def test_sampling_collects_from_improved_policy_and_evaluates_greedily_on_policy_head():
    strategy = KLENTSampling(alpha=0.03, beta=0.1)
    prediction = Prediction(
        policy_logits=torch.tensor([[0.0, 3.0, 9.0]]), action_values=torch.tensor([[9.0, 0.0, 0.0]])
    )
    mask = torch.tensor([True, True, False])
    assert strategy.select(prediction, mask, mode="evaluate").index == 1
    expected = expected_policy([0.0, 3.0, 9.0], [9.0, 0.0, 0.0], mask.tolist(), 0.03, 0.1)
    generator = torch.Generator().manual_seed(0)
    for _ in range(20):
        selection = strategy.select(prediction, mask, mode="collect", generator=generator)
        assert mask[selection.index]
        assert selection.log_probability == pytest.approx(log(expected[selection.index]), abs=1e-5)


def test_sampling_requires_both_heads():
    with pytest.raises(ValueError, match="policy logits and action values"):
        KLENTSampling().select(
            Prediction(policy_logits=torch.zeros(1, 3)), torch.ones(3, dtype=torch.bool), mode="collect"
        )


@pytest.mark.parametrize("alpha,beta", [(-0.1, 0.1), (0.1, -0.1), (0.0, 0.0), (float("nan"), 0.1), (0.1, float("inf"))])
def test_invalid_regularization_is_rejected(alpha, beta):
    with pytest.raises(ValueError):
        KLENTSampling(alpha=alpha, beta=beta)
    with pytest.raises(ValueError):
        learner(alpha=alpha, beta=beta)


@pytest.mark.parametrize("options", [
    {"return_lambda": 1.5}, {"return_lambda": -0.1}, {"buffer_size": 0}, {"batch_size": 1.5},
    {"epochs": 0}, {"learning_rate": 0.0}, {"value_loss_weight": 0.0}, {"seed": "1"},
])
def test_invalid_hyperparameters_are_rejected(options):
    with pytest.raises(ValueError):
        learner(**options)


@pytest.mark.parametrize("lam", [0.0, 0.5, exp(-1 / 8), 1.0])
def test_lambda_returns_match_equation_four(lam):
    algorithm = learner(discount=0.9, return_lambda=lam)
    rewards = [0.0, 0.25, 0.0, 1.0]
    run_trajectory(algorithm, rewards)
    values = [expected_state_value()] * len(rewards)
    expected = eq4_lambda_returns(rewards, values, 0.9, lam, bootstrap_last=False)
    torch.testing.assert_close(buffered(algorithm, "returns"), torch.tensor(expected))


def test_one_step_and_monte_carlo_limits():
    one_step = learner(discount=0.9, return_lambda=0.0)
    monte_carlo = learner(discount=0.9, return_lambda=1.0)
    rewards = [0.0, 0.0, 1.0]
    run_trajectory(one_step, rewards)
    run_trajectory(monte_carlo, rewards)
    value = expected_state_value()
    torch.testing.assert_close(buffered(one_step, "returns"), torch.tensor([0.9 * value, 0.9 * value, 1.0]))
    torch.testing.assert_close(buffered(monte_carlo, "returns"), torch.tensor([0.81, 0.9, 1.0]))


@pytest.mark.parametrize("bootstrap_on_truncation", [True, False])
def test_truncation_bootstraps_only_when_enabled(bootstrap_on_truncation):
    algorithm = learner(discount=0.5, return_lambda=0.5, bootstrap_on_truncation=bootstrap_on_truncation)
    rewards = [0.0, 0.5]
    run_trajectory(algorithm, rewards, truncated=True)
    values = [expected_state_value()] * 2
    expected = eq4_lambda_returns(rewards, values, 0.5, 0.5, bootstrap_last=bootstrap_on_truncation)
    torch.testing.assert_close(buffered(algorithm, "returns"), torch.tensor(expected))


def test_terminal_empty_next_mask_creates_finite_targets():
    algorithm = learner()
    run_trajectory(algorithm, [1.0])
    assert torch.isfinite(buffered(algorithm, "returns")).all()
    assert buffered(algorithm, "returns").tolist() == [1.0]


def test_stored_policy_targets_are_the_improved_policy_with_zero_illegal_mass():
    algorithm = learner()
    algorithm.update(sample(legal_mask=torch.tensor([True, True, False]), terminated=True))
    targets = buffered(algorithm, "policy_targets")[0]
    torch.testing.assert_close(targets, torch.tensor(expected_policy(LOGITS, Q_VALUES, [True, True, False], 0.03, 0.1)))
    assert targets[2] == 0


def test_fitting_waits_for_a_full_buffer_and_all_open_trajectories():
    algorithm = learner(buffer_size=3)
    assert algorithm.update(sample(trajectory_id=(1, 1), decision_index=0))["updated"] == 0.0
    assert algorithm.update(sample(trajectory_id=(1, 2), decision_index=1))["updated"] == 0.0
    assert algorithm.update(sample(trajectory_id=(1, 1), decision_index=2, terminated=True))["updated"] == 0.0
    assert algorithm._buffered == 2
    metrics = algorithm.update(sample(trajectory_id=(1, 2), decision_index=3, terminated=True))
    assert metrics["updated"] == 1.0
    assert metrics["samples"] == 4.0
    assert metrics["gradient_steps"] == 1.0
    assert algorithm._buffered == 0
    assert algorithm._open == {}
    assert algorithm._fits == 1


def test_duplicate_transitions_are_ignored():
    algorithm = learner()
    transition = sample()
    algorithm.update(transition)
    assert algorithm.update(transition) == {"updated": 0.0}
    assert len(algorithm._open[(1, 1)]) == 1


def test_bootstrapping_requires_a_nonempty_next_mask():
    with pytest.raises(ValueError, match="next legal mask"):
        learner().update(sample(next_legal_mask=torch.zeros(3, dtype=torch.bool)))


def test_fit_applies_the_hand_computed_cross_entropy_and_squared_error_gradient():
    model = TinyPolicyQModel()
    algorithm = learner(
        model, buffer_size=1, return_lambda=1.0, discount=1.0,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
    )
    mask = [True, True, False]
    target = torch.tensor(expected_policy(LOGITS, Q_VALUES, mask, 0.03, 0.1))
    prior = torch.tensor(LOGITS[:2]).softmax(dim=-1)
    metrics = algorithm.update(sample(
        action_index=1, reward=1.0, terminated=True, legal_mask=torch.tensor(mask),
        next_legal_mask=torch.zeros(3, dtype=torch.bool),
    ))
    assert metrics["updated"] == 1.0
    assert metrics["policy_loss"] == pytest.approx(-(target[:2] * prior.log()).sum().item(), abs=1e-6)
    assert metrics["value_loss"] == pytest.approx((Q_VALUES[1] - 1.0) ** 2)
    expected_logits = torch.tensor(LOGITS)
    expected_logits[:2] -= 0.1 * (prior - target[:2])
    expected_q = torch.tensor(Q_VALUES)
    expected_q[1] -= 0.1 * 2 * (Q_VALUES[1] - 1.0)
    torch.testing.assert_close(model.logits.detach(), expected_logits)
    torch.testing.assert_close(model.q.detach(), expected_q)


def test_epochs_and_minibatches_cover_every_sample():
    algorithm = learner(buffer_size=5, batch_size=2, epochs=3)
    metrics = run_trajectory(algorithm, [0.0, 0.0, 0.0, 0.0, 1.0])
    assert metrics[-1]["gradient_steps"] == 9.0
    assert algorithm._gradient_steps == 9


def test_state_dict_round_trip_preserves_buffer_and_continues_identically():
    control = learner(buffer_size=4, batch_size=2)
    run_trajectory(control, [0.0, 1.0], trajectory_id=(1, 1))
    resumed = learner(buffer_size=4, batch_size=2, seed=99)
    resumed.load_state_dict(control.state_dict())
    for name in ("returns", "policy_targets", "observations", "legal_masks", "action_indices"):
        assert torch.equal(buffered(resumed, name), buffered(control, name))
    first = run_trajectory(control, [0.0, -1.0], trajectory_id=(2, 1))[-1]
    second = run_trajectory(resumed, [0.0, -1.0], trajectory_id=(2, 1))[-1]
    assert first == second
    for name, value in control.model.state_dict().items():
        torch.testing.assert_close(resumed.model.state_dict()[name], value, rtol=0, atol=0)


def test_state_dict_requires_completed_trajectories_and_matching_regularization():
    algorithm = learner()
    algorithm.update(sample())
    with pytest.raises(RuntimeError, match="completed trajectories"):
        algorithm.state_dict()
    algorithm.reset()
    state = algorithm.state_dict()
    with pytest.raises(ValueError, match="alpha and beta"):
        learner(alpha=0.5).load_state_dict(state)


def test_reset_discards_open_trajectories_but_keeps_completed_samples():
    algorithm = learner()
    run_trajectory(algorithm, [1.0])
    algorithm.update(sample(trajectory_id=(2, 1)))
    algorithm.reset()
    assert algorithm._open == {}
    assert algorithm._buffered == 1
