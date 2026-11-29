# builtin
from dataclasses import replace

# external
import pytest
import torch

# internal
from src.rl.experience import LearningTransition, TransitionReplayBuffer


def transition(reward=0.0, *, action_index=0):
    return LearningTransition(
        observation=torch.tensor([[1.0, 0.0]]),
        action_index=action_index,
        reward=reward,
        next_observation=torch.tensor([[0.0, 1.0]]),
        terminated=False,
        truncated=False,
        trajectory_id=(1, 1),
        decision_index=0,
        legal_mask=torch.tensor([True, True, True]),
        next_legal_mask=torch.tensor([True, True, False]),
    )


def test_replay_wraparound_overwrites_oldest_transition():
    replay = TransitionReplayBuffer(2)
    replay.add(transition(1.0))
    replay.add(transition(2.0))
    replay.add(transition(3.0))
    sample = replay.sample(2, torch.Generator().manual_seed(7))
    assert set(sample["reward"].tolist()) == {2.0, 3.0}
    assert len(replay) == 2


def test_replay_sampling_is_reproducible_without_replacement():
    replay = TransitionReplayBuffer(5)
    for reward in range(5):
        replay.add(transition(float(reward)))
    first = replay.sample(4, torch.Generator().manual_seed(12))
    second = replay.sample(4, torch.Generator().manual_seed(12))
    for field in first:
        assert torch.equal(first[field], second[field])
    assert first["reward"].unique().numel() == 4


def test_replay_rejects_sampling_before_batch_is_available():
    replay = TransitionReplayBuffer(4)
    replay.add(transition())
    with pytest.raises(ValueError, match="enough samples"):
        replay.sample(2, torch.Generator().manual_seed(0))


def test_replay_state_round_trip_preserves_wrapped_storage():
    replay = TransitionReplayBuffer(2)
    for reward in (1.0, 2.0, 3.0):
        replay.add(transition(reward))
    state = replay.state_dict()
    restored = TransitionReplayBuffer(2)
    restored.load_state_dict(state)
    first = replay.sample(2, torch.Generator().manual_seed(4))
    second = restored.sample(2, torch.Generator().manual_seed(4))
    for field in first:
        assert torch.equal(first[field], second[field])
    with pytest.raises(ValueError, match="capacity"):
        TransitionReplayBuffer(3).load_state_dict(state)


def test_replay_fills_missing_nonbootstrap_next_mask_with_false():
    replay = TransitionReplayBuffer(1)
    sample = replace(transition(), terminated=True, next_legal_mask=None)
    replay.add(sample)
    batch = replay.sample(1, torch.Generator().manual_seed(0))
    assert not batch["next_legal_mask"].any()
