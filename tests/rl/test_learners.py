# builtin
from copy import deepcopy
from dataclasses import replace

# external
import pytest
import torch
from torch import nn

# internal
from src.rl.experience import LearningTransition
from src.rl.learn import OneStepActorCritic, OneStepSARSA
from src.rl.models import Prediction


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Parameter(torch.tensor([1.0, 2.0]))
        self.logits = nn.Parameter(torch.zeros(2))
        self.value = nn.Parameter(torch.tensor(1.0))

    def forward(self, observations):
        batch = observations.shape[0]
        return Prediction(
            action_values=self.q.unsqueeze(0).expand(batch, -1),
            policy_logits=self.logits.unsqueeze(0).expand(batch, -1),
            values=self.value.expand(batch),
        )


def sample(**kwargs):
    transition = LearningTransition(
        observation=torch.ones(1, 1), action_index=0, reward=0.0,
        next_observation=torch.ones(1, 1), terminated=False, truncated=False,
        trajectory_id=(1, 1), decision_index=0, legal_mask=torch.tensor([True, True]),
    )
    return replace(transition, **kwargs)


def test_sarsa_uses_executed_next_action_and_detaches_target():
    model = TinyModel()
    learner = OneStepSARSA(model, discount=0.5, learning_rate=0.1)
    transition = sample(reward=3.0, next_action_index=1)
    metrics = learner.update(transition)
    assert metrics["target"] == 4.0
    assert metrics["delta"] == 3.0
    torch.testing.assert_close(model.q, torch.tensor([1.3, 2.0]))
    assert learner.update(transition) == {"updated": 0.0}


def test_sarsa_waits_without_consuming_then_accepts_enriched_transition():
    model = TinyModel()
    learner = OneStepSARSA(model)
    transition = sample()
    assert learner.update(transition)["waiting_for_next_action"] == 1
    assert learner.update(replace(transition, next_action_index=1))["updated"] == 1


def test_terminal_sarsa_needs_no_next_action_or_bootstrap():
    learner = OneStepSARSA(TinyModel(), learning_rate=0.1)
    metrics = learner.update(sample(reward=-1.0, terminated=True))
    assert metrics["target"] == -1.0
    torch.testing.assert_close(learner.model.q, torch.tensor([0.8, 2.0]))


def test_actor_critic_losses_and_semigradients_match_small_example():
    model = TinyModel()
    learner = OneStepActorCritic(model, discount=0.5, learning_rate=0.1)
    metrics = learner.update(sample())
    assert metrics["target"] == 0.5
    assert metrics["delta"] == -0.5
    assert metrics["value_loss"] == 0.125
    torch.testing.assert_close(model.value, torch.tensor(0.95))
    torch.testing.assert_close(model.logits, torch.tensor([-0.025, 0.025]))


def test_actor_discounts_are_per_trajectory_and_reset_at_boundaries():
    learner = OneStepActorCritic(TinyModel(), discount=0.5)
    assert learner.update(sample())["policy_discount"] == 1.0
    assert learner.update(sample(trajectory_id=(1, 2), decision_index=1))["policy_discount"] == 1.0
    assert learner.update(sample(decision_index=3))["policy_discount"] == 0.5
    learner.update(sample(decision_index=4, terminated=True))
    assert (1, 1) not in learner._policy_discounts
    assert learner._policy_discounts[(1, 2)] == 0.5
    learner.reset()
    assert learner._policy_discounts == {}


def test_actor_masks_illegal_actions_out_of_loss():
    model = TinyModel()
    learner = OneStepActorCritic(model)
    learner.update(sample(legal_mask=torch.tensor([True, False]), terminated=True))
    torch.testing.assert_close(model.logits, torch.zeros(2))


@pytest.mark.parametrize("bootstrap,target", [(True, 0.5), (False, 0.0)])
def test_actor_truncation_bootstrap_is_explicit(bootstrap, target):
    learner = OneStepActorCritic(TinyModel(), discount=0.5, bootstrap_on_truncation=bootstrap)
    assert learner.update(sample(truncated=True))["target"] == target


def test_sarsa_does_not_invent_an_action_at_truncation():
    learner = OneStepSARSA(TinyModel())
    with pytest.raises(ValueError, match="next action"):
        learner.update(sample(truncated=True))


@pytest.mark.parametrize("kind", [OneStepSARSA, OneStepActorCritic])
def test_optimizer_and_temporal_state_checkpoint_roundtrip(kind):
    model = TinyModel()
    learner = kind(model, optimizer=torch.optim.Adam(model.parameters(), lr=0.01))
    learner.update(sample(next_action_index=1))
    checkpoint = deepcopy(learner.state_dict())
    other_model = TinyModel()
    restored = kind(other_model, optimizer=torch.optim.Adam(other_model.parameters(), lr=0.5))
    restored.load_state_dict(checkpoint)
    transition = sample(decision_index=1, next_action_index=1)
    assert restored.update(transition) == learner.update(transition)
    for actual, expected in zip(other_model.parameters(), model.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
