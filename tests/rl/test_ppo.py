# builtin
from copy import deepcopy
from dataclasses import replace

# external
import pytest
import torch
from torch import nn
from torch.optim import SGD

# internal
from src.game.agent import GameAgent
from src.game.collect import GameCollector, GameTrajectoryAdapter
from src.game.elements import GameAction
from src.game.learn import GameTransitionEncoder
from src.game.models import build_model
from src.game.train import GameTrainer
from src.rl.agent.selection import PolicySampling
from src.rl.experience import Decision, LearningTransition
from src.rl.learn.advantage import generalized_advantages
from src.rl.learn.ppo import ProximalPolicyOptimization
from src.rl.models import Prediction


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(2))
        self.value = nn.Parameter(torch.tensor(1.0))

    def forward(self, observations):
        batch = observations.shape[0]
        return Prediction(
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


def learner(model, **kwargs):
    options = {
        "discount": 0.5, "epochs": 1, "value_loss_weight": 1.0, "entropy_weight": 0.0,
        "max_grad_norm": None, "normalize_advantages": False,
        "optimizer": SGD(model.parameters(), lr=0.1),
    }
    return ProximalPolicyOptimization(model, **{**options, **kwargs})


def episode():
    return [
        sample(decision_index=0),
        sample(decision_index=2),
        sample(decision_index=4, reward=1.0, terminated=True),
    ]


def estimate(transitions, values, next_values, trace_lambda):
    return generalized_advantages(
        transitions, torch.tensor(values), torch.tensor(next_values),
        discount=0.5, trace_lambda=trace_lambda,
    )


def test_lambda_zero_gives_one_step_deltas():
    result = estimate(episode(), [0.2, 0.4, 0.6], [0.4, 0.6, 9.0], 0.0)
    torch.testing.assert_close(result.advantages, torch.tensor([0.0, -0.1, 0.4]))


def test_lambda_one_gives_discounted_return_minus_value():
    result = estimate(episode(), [0.2, 0.4, 0.6], [0.4, 0.6, 9.0], 1.0)
    torch.testing.assert_close(result.returns, torch.tensor([0.25, 0.5, 1.0]))
    torch.testing.assert_close(result.advantages, torch.tensor([0.05, 0.1, 0.4]))


def test_intermediate_lambda_matches_hand_computation():
    result = estimate(episode(), [0.2, 0.4, 0.6], [0.4, 0.6, 9.0], 0.5)
    torch.testing.assert_close(result.advantages, torch.tensor([0.0, 0.0, 0.4]))


def test_trajectories_do_not_share_credit_and_input_order_is_irrelevant():
    winner = episode()
    loser = [
        sample(trajectory_id=(1, 2), decision_index=1),
        sample(trajectory_id=(1, 2), decision_index=3, reward=-1.0, terminated=True),
    ]
    mixed = [loser[1], winner[0], loser[0], winner[2], winner[1]]
    result = estimate(mixed, [0.0] * 5, [0.0] * 5, 1.0)
    torch.testing.assert_close(result.advantages, torch.tensor([-1.0, 0.25, -0.5, 1.0, 0.5]))


def test_truncation_bootstraps_only_when_requested():
    cutoff = [sample(truncated=True)]
    values, next_values = torch.tensor([0.0]), torch.tensor([2.0])
    kept = generalized_advantages(cutoff, values, next_values, discount=0.5, trace_lambda=1.0)
    dropped = generalized_advantages(
        cutoff, values, next_values, discount=0.5, trace_lambda=1.0, bootstrap_on_truncation=False
    )
    assert kept.advantages.item() == 1.0
    assert dropped.advantages.item() == 0.0


def test_first_epoch_matches_actor_critic_gradients():
    model = TinyModel()
    metrics = learner(model).fit([sample(reward=3.0, terminated=True)])
    torch.testing.assert_close(model.logits, torch.tensor([0.1, -0.1]))
    torch.testing.assert_close(model.value, torch.tensor(1.2))
    assert metrics["value_loss"] == 2.0
    assert metrics["clip_fraction"] == 0.0


def test_clipping_stops_policy_updates_beyond_the_ratio_bound():
    model = TinyModel()
    optimizer = SGD([
        {"params": [model.logits], "lr": 1.0},
        {"params": [model.value], "lr": 0.0},
    ])
    metrics = learner(model, optimizer=optimizer, epochs=3).fit([sample(reward=3.0, terminated=True)])
    torch.testing.assert_close(model.logits, torch.tensor([1.0, -1.0]))
    assert metrics["clip_fraction"] == 1.0


def test_illegal_actions_receive_no_gradient_and_stay_finite():
    model = TinyModel()
    transition = sample(reward=1.0, terminated=True, legal_mask=torch.tensor([True, False]))
    metrics = learner(model, entropy_weight=0.5).fit([transition])
    torch.testing.assert_close(model.logits, torch.zeros(2))
    assert metrics["entropy"] == 0.0


def test_illegal_recorded_action_is_rejected():
    with pytest.raises(ValueError):
        learner(TinyModel()).fit([sample(legal_mask=torch.tensor([False, True]))])


def test_behavior_statistics_are_frozen_across_minibatches():
    model = TinyModel()
    rollout = [sample(decision_index=index, trajectory_id=(index, 1), reward=1.0, terminated=True) for index in range(4)]
    learner(model, batch_size=1, epochs=1).fit(rollout)
    torch.testing.assert_close(model.value, torch.tensor(1.0))


def test_fits_a_real_self_play_game():
    torch.manual_seed(0)
    model = build_model("actor_critic")
    collector = GameCollector(GameAgent(model, PolicySampling(), generator=torch.Generator().manual_seed(0)))
    collector.reset()
    collector.collect_trajectory(lambda steps, state: False)
    encoder = GameTransitionEncoder()
    rollout = [
        encoder.encode(transition, episode_id=0)
        for transition in collector.get_trajectory(GameTrajectoryAdapter())
    ]
    before = [parameter.clone() for parameter in model.parameters()]
    metrics = ProximalPolicyOptimization(model, batch_size=16).fit(rollout)
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert any(not torch.equal(old, new) for old, new in zip(before, model.parameters()))


MOVES = [(0, 0), (2, 0), (2, 1), (0, 1), (0, 2), (2, 2),
         (4, 0), (0, 3), (0, 4), (4, 1), (4, 2), (0, 5)]
TRAINER_OPTIONS = {
    "seed": 7,
    "plot_metrics": False,
    "learner_kwargs": {"rollout_episodes": 2, "batch_size": 8, "epochs": 2},
}


@pytest.fixture
def scripted(monkeypatch):
    def act(self, state, *, mode="collect"):
        return Decision(GameAction(state.get_player_index(), MOVES[int((state.board != 0).sum())]))
    monkeypatch.setattr(GameAgent, "act", act)


def test_trainer_holds_the_policy_fixed_until_the_rollout_is_complete(tmp_path, scripted):
    trainer = GameTrainer(str(tmp_path / "ppo"), "ppo", **TRAINER_OPTIONS)
    before = deepcopy(trainer.learner.model.state_dict())
    trainer.run_train_episode()
    assert trainer.learner_updates == 0
    assert len(trainer.learner._rollout) == len(MOVES)
    assert all(torch.equal(value, before[name]) for name, value in trainer.learner.model.state_dict().items())
    trainer.run_train_episode()
    assert trainer.learner_updates == 6
    assert trainer.learner._rollout == []
    assert any(not torch.equal(value, before[name]) for name, value in trainer.learner.model.state_dict().items())


def test_rollout_keeps_both_players_terminal_credit(tmp_path, scripted):
    trainer = GameTrainer(str(tmp_path / "ppo"), "ppo", **TRAINER_OPTIONS)
    trainer.run_train_episode()
    terminal = [sample for sample in trainer.learner._rollout if sample.terminated]
    assert {sample.trajectory_id[1]: sample.reward for sample in terminal} == {1: 1.0, 2: -1.0}


def test_trainer_checkpoint_resume_matches_uninterrupted_training(tmp_path, scripted):
    output = str(tmp_path / "ppo-resume")
    control = GameTrainer(output, "ppo", **TRAINER_OPTIONS)
    control.run_train_episode()
    control.save_results()
    control.run_train_episode()
    resumed = GameTrainer(output, "ppo", **{**TRAINER_OPTIONS, "seed": 99, "resume": True})
    assert len(resumed.learner._rollout) == len(MOVES)
    resumed.run_train_episode()
    assert resumed.learner_updates == control.learner_updates == 6
    assert torch.equal(resumed.learner.sampler.get_state(), control.learner.sampler.get_state())
    assert resumed.logger.state_dict() == control.logger.state_dict()
    for name, value in control.learner.model.state_dict().items():
        torch.testing.assert_close(resumed.learner.model.state_dict()[name], value, rtol=0, atol=0)


def test_value_warmup_leaves_the_policy_untouched_until_it_ends():
    from src.game.agent import GameAgent
    from src.game.collect import GameCollector, GameTrajectoryAdapter
    from src.game.learn import GameTransitionEncoder
    from src.game.models import build_model
    from src.rl.agent.selection import PolicySampling

    torch.manual_seed(0)
    model = build_model("ppo")
    collector = GameCollector(GameAgent(model, PolicySampling(), generator=torch.Generator().manual_seed(0)))
    collector.reset()
    collector.collect_trajectory(lambda steps, state: False)
    encoder = GameTransitionEncoder()
    transitions = [encoder.encode(t, episode_id=0) for t in collector.get_trajectory(GameTrajectoryAdapter())]
    learner = ProximalPolicyOptimization(model, value_warmup_fits=1, epochs=1, seed=0)
    policy = {name: value.clone() for name, value in model.state_dict().items() if name.startswith("policy")}
    value = {name: tensor.clone() for name, tensor in model.state_dict().items() if name.startswith("value")}
    assert policy and value
    learner.fit(transitions)
    state = model.state_dict()
    assert all(torch.equal(state[name], tensor) for name, tensor in policy.items())
    assert any(not torch.equal(state[name], tensor) for name, tensor in value.items())
    assert learner.state_dict()["fits"] == 1
    learner.fit(transitions)
    assert any(not torch.equal(model.state_dict()[name], tensor) for name, tensor in policy.items())
    with pytest.raises(ValueError):
        ProximalPolicyOptimization(model, value_warmup_fits=-1)
