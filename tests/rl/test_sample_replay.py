# builtin
from copy import deepcopy

# external
import pytest

# internal
from src.rl.experience import SampleReplayBuffer


def test_ring_evicts_oldest_samples_across_multiple_wraps():
    replay = SampleReplayBuffer[int](3, seed=543)
    replay.extend(range(8))
    assert len(replay) == 3
    assert set(replay.sample(3)) == {5, 6, 7}
    replay.add(8)
    assert set(replay.sample(3)) == {6, 7, 8}


def test_sampling_waits_for_minimum_fill_and_sufficient_batch_size():
    replay = SampleReplayBuffer[int](5, min_size=3)
    assert not replay.can_sample(1)
    replay.extend([1, 2])
    with pytest.raises(ValueError, match='insufficient'):
        replay.sample(1)
    replay.add(3)
    assert replay.can_sample(3)
    assert not replay.can_sample(4)
    assert not replay.can_sample(6)
    assert set(replay.sample(3)) == {1, 2, 3}
    assert len(replay) == 3


def test_sampling_is_seeded_without_replacement_and_uniform():
    first, second = SampleReplayBuffer[int](4, seed=543), SampleReplayBuffer[int](4, seed=543)
    for replay in (first, second):
        replay.extend(range(4))
    assert [first.sample(3) for _ in range(20)] == [second.sample(3) for _ in range(20)]
    assert len(set(first.sample(4))) == 4
    counts = [0] * 4
    for _ in range(4000):
        counts[first.sample(1)[0]] += 1
    assert all(abs(count - 1000) < 150 for count in counts)


def test_mutable_items_and_checkpoint_snapshots_are_isolated():
    replay = SampleReplayBuffer[dict](2, seed=543)
    item = {'values': [1]}
    replay.add(item)
    item['values'].append(2)
    sampled = replay.sample(1)[0]
    assert sampled == {'values': [1]}
    sampled['values'].append(3)
    saved = replay.state_dict()
    saved['items'][0]['values'].append(4)
    assert replay.sample(1) == [{'values': [1]}]


@pytest.mark.parametrize('count', [0, 2, 8])
def test_checkpoint_restores_sampling_and_future_fifo_eviction(count):
    replay = SampleReplayBuffer[int](3, min_size=2, seed=543)
    replay.extend(range(count))
    if replay.can_sample(2):
        replay.sample(2)
    restored = SampleReplayBuffer[int](3, min_size=2, seed=0)
    restored.load_state_dict(replay.state_dict())
    for value in range(10, 15):
        replay.add(value)
        restored.add(value)
    assert [restored.sample(2) for _ in range(10)] == [replay.sample(2) for _ in range(10)]


@pytest.mark.parametrize('options', [
    {'capacity': 0}, {'capacity': True}, {'capacity': 2.5},
    {'capacity': 3, 'min_size': 0}, {'capacity': 3, 'min_size': 4},
    {'capacity': 3, 'seed': 'bad'},
])
def test_invalid_configuration_is_rejected(options):
    with pytest.raises(ValueError):
        SampleReplayBuffer(**options)


@pytest.mark.parametrize('size', [0, -1, True, 1.5])
def test_invalid_batch_size_is_rejected(size):
    with pytest.raises(ValueError, match='batch size'):
        SampleReplayBuffer(3).sample(size)


@pytest.mark.parametrize('change', [
    {'capacity': 4}, {'min_size': 2}, {'next_index': -1},
    {'next_index': 0}, {'format_version': 2},
])
def test_invalid_checkpoint_does_not_replace_buffer_contents(change):
    replay = SampleReplayBuffer[int](3, seed=543)
    replay.add(7)
    saved = deepcopy(replay.state_dict())
    saved.update(change)
    with pytest.raises(ValueError):
        replay.load_state_dict(saved)
    assert replay.sample(1) == [7]
