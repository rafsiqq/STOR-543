# builtin
from copy import deepcopy

# external
import pytest
import torch

# internal
from src.game.agent import GameAgent
from src.game.elements import GameAction
from src.game.train import GameTrainer
from src.rl.experience import Decision


MOVES = [(0, 0), (2, 0), (2, 1), (0, 1), (0, 2), (2, 2),
         (4, 0), (0, 3), (0, 4), (4, 1), (4, 2), (0, 5)]


@pytest.fixture
def scripted(monkeypatch):
    def act(self, state, *, mode="collect"):
        return Decision(GameAction(state.get_player_index(), MOVES[int((state.board != 0).sum())]))
    monkeypatch.setattr(GameAgent, "act", act)


@pytest.mark.parametrize("family", ["cnn", "feedforward"])
@pytest.mark.parametrize("algorithm", ["sarsa", "actor_critic", "td_lambda", "sarsa_lambda"])
def test_online_episode_updates_every_action_once(tmp_path, scripted, algorithm, family):
    trainer = GameTrainer(str(tmp_path / algorithm), algorithm, model=family, seed=4, plot_metrics=False)
    before = deepcopy(trainer.learner.model.state_dict())
    updates = []
    original = trainer.learner.update
    def update(sample):
        metrics = original(sample)
        if metrics["updated"]:
            updates.append(sample)
        return metrics
    trainer.learner.update = update
    metrics = trainer.run_train_episode()
    assert trainer.learner_updates == len(MOVES)
    assert sorted(sample.decision_index for sample in updates) == list(range(len(MOVES)))
    assert metrics == {"episode_reward/player_1": 1.0, "episode_reward/player_2": -1.0, "episode_length": 12}
    assert any(not torch.equal(value, before[name]) for name, value in trainer.learner.model.state_dict().items())
    if algorithm == "actor_critic":
        for role in ("policy", "value"):
            assert any(
                not torch.equal(value, before[f"models.{role}.{name}"])
                for name, value in trainer.learner.model.models[role].state_dict().items()
            )
    terminal = [sample for sample in updates if sample.terminated]
    assert {sample.trajectory_id[1]: sample.reward for sample in terminal} == {1: 1.0, 2: -1.0}
    trainer.run_train_episode()
    assert trainer.completed_episodes == 2
    assert trainer.learner_updates == 24
    assert len(trainer.collector.trajectory) == 12
    if algorithm == "actor_critic":
        assert trainer.learner._policy_discounts == {}
    if algorithm in ("td_lambda", "sarsa_lambda"):
        assert trainer.learner._traces == trainer.learner._trace_decays == {}


@pytest.mark.parametrize("algorithm", ["sarsa", "actor_critic", "td_lambda", "sarsa_lambda"])
def test_checkpoint_resume_matches_uninterrupted_training(tmp_path, scripted, algorithm):
    output = str(tmp_path / algorithm)
    control = GameTrainer(output, algorithm, model="feedforward", seed=7, plot_metrics=False)
    control.run_train_episode()
    control.save_results()
    expected_random = torch.rand(4, generator=control.collector.agent.generator)
    control.run_train_episode()
    resumed = GameTrainer(output, algorithm, model="feedforward", seed=99, resume=True, plot_metrics=False)
    assert torch.equal(torch.rand(4, generator=resumed.collector.agent.generator), expected_random)
    resumed.run_train_episode()
    assert resumed.environment_steps == control.environment_steps == 24
    assert resumed.learner_updates == control.learner_updates == 24
    for name, value in control.learner.model.state_dict().items():
        torch.testing.assert_close(resumed.learner.model.state_dict()[name], value, rtol=0, atol=0)
    if algorithm in ("sarsa", "sarsa_lambda"):
        assert resumed.collector.agent.strategy.epsilon == control.collector.agent.strategy.epsilon
    assert resumed.logger.state_dict() == control.logger.state_dict()


def test_independent_trainers_have_independent_logs(tmp_path, scripted):
    first = GameTrainer(str(tmp_path / "first"), "sarsa", model="feedforward", plot_metrics=False)
    second = GameTrainer(str(tmp_path / "second"), "sarsa", model="feedforward", plot_metrics=False)
    first.run_train_episode()
    assert first.logger.state_dict()["data"]
    assert second.logger.state_dict()["data"] == {}


def test_checkpoint_requires_episode_boundary(tmp_path, scripted, monkeypatch):
    trainer = GameTrainer(str(tmp_path), "sarsa", model="feedforward", plot_metrics=False)
    original = trainer.learner.update
    def update(sample):
        with pytest.raises(RuntimeError, match="between episodes"):
            trainer.save_results()
        return original(sample)
    monkeypatch.setattr(trainer.learner, "update", update)
    trainer.run_train_episode()


def test_dqn_replay_stores_each_transition_once_and_persists_across_episodes(tmp_path, scripted):
    trainer = GameTrainer(
        str(tmp_path / "dqn"),
        "dqn", model="feedforward",
        seed=3,
        plot_metrics=False,
        strategy_kwargs={"epsilon": 1.0},
        learner_kwargs={
            "batch_size": 1,
            "warmup_transitions": 2,
            "buffer_capacity": 32,
            "update_every": 4,
            "target_update_interval": 3,
        },
    )
    trainer.run_train_episode()
    assert len(trainer.learner.replay) == 12
    assert trainer.learner._stored == 12
    assert trainer.learner_updates == 3
    trainer.run_train_episode()
    assert len(trainer.learner.replay) == 24
    assert trainer.learner._stored == 24


@pytest.mark.parametrize("family", ["cnn", "feedforward", "resnet"])
@pytest.mark.parametrize("double_q", [False, True])
def test_dqn_checkpoint_resume_matches_uninterrupted_training(tmp_path, scripted, family, double_q):
    output = str(tmp_path / "dqn-resume")
    options = {
        "seed": 7,
        "plot_metrics": False,
        "strategy_kwargs": {"epsilon": 1.0},
        "learner_kwargs": {
            "batch_size": 2,
            "warmup_transitions": 2,
            "buffer_capacity": 32,
            "update_every": 2,
            "target_update_interval": 3,
            "double_q": double_q,
            "target_clip": 1.0 if double_q else None,
        },
    }
    control = GameTrainer(output, "dqn", model=family, **options)
    control.run_train_episode()
    control.save_results()
    control.run_train_episode()

    resumed = GameTrainer(output, "dqn", model=family, **{**options, "seed": 99, "resume": True})
    resumed.run_train_episode()
    assert resumed.learner_updates == control.learner_updates
    assert resumed.learner._stored == control.learner._stored
    assert resumed.learner._gradient_steps == control.learner._gradient_steps
    assert torch.equal(resumed.learner.sampler.get_state(), control.learner.sampler.get_state())
    assert resumed.collector.agent.strategy.epsilon == control.collector.agent.strategy.epsilon
    assert resumed.logger.state_dict() == control.logger.state_dict()
    for model_a, model_b in (
        (resumed.learner.model, control.learner.model),
        (resumed.learner.target_model, control.learner.target_model),
    ):
        for name, value in model_a.state_dict().items():
            torch.testing.assert_close(value, model_b.state_dict()[name], rtol=0, atol=0)
    restored_replay = resumed.learner.replay.state_dict()
    control_replay = control.learner.replay.state_dict()
    assert restored_replay["position"] == control_replay["position"]
    assert restored_replay["size"] == control_replay["size"]
    for name in restored_replay["storage"]:
        assert torch.equal(
            restored_replay["storage"][name], control_replay["storage"][name]
        )


@pytest.mark.parametrize("algorithm,budget", [("td_lambda", 2), ("sarsa_lambda", 3)])
def test_collection_cutoff_preserves_a_players_pending_trace(tmp_path, scripted, algorithm, budget):
    trainer = GameTrainer(str(tmp_path), algorithm, model="feedforward", seed=7, plot_metrics=False)
    trainer.collector.reset()
    trainer.collector.collect_trajectory(lambda steps, state: steps >= budget)
    for transition in trainer.collector.get_trajectory(trainer.adapter):
        trainer.learner.update(trainer.encode_transition(transition, episode_id=1))
    before = [trace.clone() for trace in trainer.learner._traces[(1, 2)]]
    trainer.collector.collect_trajectory(lambda steps, state: steps >= 1)
    for transition in trainer.collector.get_trajectory(trainer.adapter):
        trainer.learner.update(trainer.encode_transition(transition, episode_id=1))
    assert (1, 1) in trainer.learner._traces
    for expected, actual in zip(before, trainer.learner._traces[(1, 2)]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
