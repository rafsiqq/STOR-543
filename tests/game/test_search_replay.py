# builtin

# external
import pytest
import torch

# internal
from src.game.collect import GameSearchReplayBuffer, GameSearchSample
from src.game.elements import GameAction, GameState
from src.game.environment import GameSimulator
from src.game.learn import GameSearchSampleEncoder
from src.game.models import build_model
from src.rl.learn import SearchBatchLearner


def sample(index):
    state = GameSimulator().transition(GameState(), GameAction(1, (0, 0))).next_state
    return GameSearchSample(
        state=state,
        policy_target={GameAction(2, (1, 3)): 0.75, GameAction(2, (2, 4)): 0.25},
        outcome=-1.0,
        player_index=2,
        decision_index=index,
    )


def signature(samples):
    return [(item.decision_index, item.state.get_state_key(), item.policy_target, item.outcome) for item in samples]


def test_replay_copies_policy_targets_and_preserves_immutable_state():
    replay = GameSearchReplayBuffer(3, seed=543)
    original = sample(0)
    replay.add(original)
    original.policy_target.clear()
    sampled = replay.sample(1)[0]
    assert len(sampled.policy_target) == 2
    assert sampled.state is original.state
    sampled.policy_target.clear()
    assert len(replay.sample(1)[0].policy_target) == 2
    with pytest.raises(ValueError):
        sampled.state.board[0, 0] = 2


def test_torch_checkpoint_roundtrip_preserves_replay_and_rng(tmp_path):
    replay = GameSearchReplayBuffer(3, min_size=2, seed=543)
    replay.extend(sample(index) for index in range(5))
    replay.sample(2)
    path = tmp_path / 'replay.pt'
    torch.save(replay.state_dict(), path)
    restored = GameSearchReplayBuffer(3, min_size=2, seed=0)
    restored.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    assert signature(restored.sample(2)) == signature(replay.sample(2))
    replay.add(sample(5))
    restored.add(sample(5))
    actual, expected = restored.sample(3), replay.sample(3)
    assert signature(actual) == signature(expected)
    assert {item.decision_index for item in actual} == {3, 4, 5}
    for item in actual:
        assert not item.state.board.flags.writeable
    actual_batch = GameSearchSampleEncoder().encode_batch(actual)
    expected_batch = GameSearchSampleEncoder().encode_batch(expected)
    for name in ('observations', 'legal_masks', 'policy_targets', 'outcomes'):
        torch.testing.assert_close(getattr(actual_batch, name), getattr(expected_batch, name), rtol=0, atol=0)


def test_replayed_game_samples_feed_the_batch_learner_repeatedly():
    replay = GameSearchReplayBuffer(3, min_size=2, seed=543)
    replay.extend(sample(index) for index in range(4))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(543)
        model = build_model('alphazero', 'feedforward')
    learner = SearchBatchLearner(model)
    encoder = GameSearchSampleEncoder()
    for _ in range(2):
        batch = encoder.encode_batch(replay.sample(2))
        metrics = learner.update(batch)
        assert metrics['updated'] == 1.0
        assert metrics['batch_size'] == 2.0
    assert learner.updates == 2
    assert len(replay) == 3
