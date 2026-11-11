from dataclasses import dataclass
from unittest.mock import Mock

import pytest

from src.rl.elements import Action, Reward, State
from src.rl.log import Logger
from src.rl.train import EpisodicTrainer, StepHistory, StepRecord


@dataclass(frozen=True)
class TinyAction(Action):
    index: int


class TinyState(State[int]):
    def __init__(self, index):
        self.index = index
        super().__init__()
        self._terminal = index == 2

    def _set_state_representation(self):
        self._representation = self.index

    def get_valid_actions(self):
        return [] if self.is_terminal() else [TinyAction(self.index)]


@dataclass
class TinyReward(Reward):
    value: float

    def get_reward_from(self, state, action):
        # In particular, logging must receive the old state, not the new one.
        assert state.index == action.index
        return self.value


class TinyEnvironment:
    def reset(self):
        self.state = TinyState(0)
        return self.state

    def step(self, action):
        assert action.index == self.state.index
        reward = TinyReward(0.25 if action.index == 0 else 1.0)
        self.state = TinyState(self.state.index + 1)
        return self.state, reward


class TinyAgent:
    def reset(self):
        self.executed = []
        self.updates = []

    def decide_train(self, state):
        action = TinyAction(state.index)
        self.executed.append((state, action))
        return action

    def improve(self, state, action, reward, next_state, next_action):
        self.updates.append((state, action, reward, next_state, next_action))
        return {}


class TinyTrainer(EpisodicTrainer):
    def _setup_environment(self):
        self._environment = TinyEnvironment()

    def _setup_agent(self):
        self._agent = TinyAgent()


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.setattr(Logger, 'get_instance', Mock(return_value=Mock()))
    trainer = TinyTrainer('unused')
    trainer.train_episode = 1
    return trainer


@pytest.mark.parametrize('next_index,has_action,expected', [
    (None, False, False), (None, True, False),
    (1, False, False), (1, True, True),
    (2, False, True), (2, True, True),
])
def test_record_readiness_uses_terminal_state(next_index, has_action, expected):
    record = StepRecord(
        TinyState(0), TinyAction(0), TinyReward(0.25),
        next_state=None if next_index is None else TinyState(next_index),
        next_action=TinyAction(1) if has_action else None,
    )
    assert record.is_update_ready() == expected


def test_terminal_completion_clears_action_and_overrides_reward():
    record = StepRecord(TinyState(0), TinyAction(0), TinyReward(0.0))
    record.set_next_transition(TinyState(1), TinyAction(1))
    reward = TinyReward(-1.0)
    record.set_terminal_state(TinyState(2), override_reward=reward)
    assert record.is_update_ready()
    assert record.next_action is None
    assert record.reward is reward


def test_history_excludes_pending_and_processed_records():
    history = StepHistory()
    history.append_next(TinyState(0), TinyAction(0), TinyReward(0.25))
    assert history.get_unprocessed_update_steps() == []
    history.append_next(TinyState(1), TinyAction(1), TinyReward(1.0))
    ready = history.get_unprocessed_update_steps()
    assert len(ready) == 1
    assert ready[0].state.index == 0
    ready[0].processed = True
    assert history.get_unprocessed_update_steps() == []
    history.append_terminal(TinyState(2))
    ready = history.get_unprocessed_update_steps()
    assert len(ready) == 1
    assert ready[0].state.index == 1
    assert ready[0].next_action is None


def test_base_trainer_updates_once_with_executed_next_action(trainer):
    trainer.run_train_episode()
    updates = trainer._agent.updates
    assert len(updates) == 2
    first, last = updates
    state, action, reward, next_state, next_action = first
    assert state is trainer._agent.executed[0][0]
    assert action is trainer._agent.executed[0][1]
    assert next_state is trainer._agent.executed[1][0]
    assert next_action is trainer._agent.executed[1][1]
    assert reward.value == 0.25
    assert last[0] is next_state
    assert last[1] is next_action
    assert last[2].value == 1.0
    assert last[3].is_terminal()
    assert last[4] is None
    assert trainer._step_history.get_unprocessed_update_steps() == []
    trainer._train_history(trainer._step_history, 2)
    assert len(trainer._agent.updates) == 2


def test_base_trainer_aggregates_scalar_reward_metrics(trainer):
    trainer.run_train_episode()
    trainer._logger.log_scalar.assert_any_call('episode_reward', 1.25, episode=1)
    trainer._logger.log_scalar.assert_any_call('episode_length', 2, episode=1)


def test_base_trainer_resets_history_between_episodes(trainer):
    trainer.run_train_episode()
    old_history = trainer._step_history
    trainer.run_train_episode()
    assert trainer._step_history is not old_history
    assert len(trainer._step_history.history) == 2
    assert len(trainer._agent.updates) == 2
