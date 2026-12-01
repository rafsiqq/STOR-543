# builtin
from dataclasses import replace

# external
import numpy as np
import pytest
import torch

# internal
from src.game.collect import GameSearchSample
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM, POLICY_OUT_DIM
from src.game.elements import GameAction, GameState
from src.game.environment import GameSimulator
from src.game.learn import GameSearchSampleEncoder
from src.game.models import build_model
from src.rl.learn import SearchBatchLearner


def make_samples():
    state = GameState()
    states = [state]
    for move in [(0, 0), (0, 1), (0, 2)]:
        state = GameSimulator().transition(state, GameAction(state.get_player_index(), move)).next_state
        states.append(state)
    samples = []
    for index, state in enumerate(states):
        player = state.get_player_index()
        samples.append(GameSearchSample(
            state=state,
            policy_target={GameAction(player, (1, 3)): 0.25, GameAction(player, (2, 4)): 0.75},
            outcome=1.0 if player == 1 else -1.0,
            player_index=player,
            decision_index=index,
        ))
    return samples


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_batch_preserves_perspectives_turn_phase_and_board_action_indices(dtype):
    samples = make_samples()
    batch = GameSearchSampleEncoder().encode_batch(samples, device=torch.device('cpu'), dtype=dtype)
    assert batch.observations.shape == (4, MODEL_IN_DIM)
    assert batch.legal_masks.shape == batch.policy_targets.shape == (4, POLICY_OUT_DIM)
    assert batch.outcomes.shape == (4,)
    assert batch.legal_masks.dtype == torch.bool
    for tensor in (batch.observations, batch.policy_targets, batch.outcomes):
        assert tensor.dtype == dtype
        assert tensor.device.type == 'cpu'
        assert not tensor.requires_grad
    assert batch.observations[:, -2:].tolist() == [[0, 1], [1, 0], [0, 1], [1, 0]]
    assert batch.outcomes.tolist() == [1.0, -1.0, -1.0, 1.0]
    cells = BOARD_SIZE ** 2
    for row, sample in enumerate(samples):
        board = sample.state.board.reshape(-1)
        assert torch.equal(batch.observations[row, :cells], torch.tensor(board == sample.player_index, dtype=dtype))
        assert torch.equal(batch.observations[row, cells:2 * cells], torch.tensor(board == 3 - sample.player_index, dtype=dtype))
        assert torch.equal(batch.legal_masks[row], torch.tensor(board == 0))
        assert batch.policy_targets[row, BOARD_SIZE + 3].item() == 0.25
        assert batch.policy_targets[row, 2 * BOARD_SIZE + 4].item() == 0.75
    assert torch.equal(batch.policy_targets.sum(dim=1), torch.ones(4, dtype=dtype))
    assert torch.count_nonzero(batch.policy_targets).item() == 8
    assert torch.count_nonzero(batch.policy_targets[~batch.legal_masks]).item() == 0
    samples[0].policy_target.clear()
    assert batch.policy_targets[0, BOARD_SIZE + 3].item() == 0.25


def test_single_sample_retains_batch_dimension():
    sample = make_samples()[1]
    batch = GameSearchSampleEncoder().encode(sample)
    assert batch.observations.shape == (1, MODEL_IN_DIM)
    assert batch.legal_masks.shape == batch.policy_targets.shape == (1, POLICY_OUT_DIM)
    assert batch.outcomes.tolist() == [-1.0]


def test_empty_batch_has_consistent_shapes_and_requested_dtype():
    batch = GameSearchSampleEncoder().encode_batch([], dtype=torch.float64)
    assert batch.observations.shape == (0, MODEL_IN_DIM)
    assert batch.legal_masks.shape == batch.policy_targets.shape == (0, POLICY_OUT_DIM)
    assert batch.outcomes.shape == (0,)
    assert batch.policy_targets.dtype == batch.outcomes.dtype == torch.float64
    assert batch.legal_masks.dtype == torch.bool


@pytest.mark.parametrize('failure', [
    'wrong_player', 'occupied', 'wrong_action_player', 'empty_policy', 'negative',
    'nan_policy', 'unnormalized', 'nan_outcome', 'out_of_range_outcome', 'terminal', 'board_size',
])
def test_invalid_samples_are_rejected(failure):
    sample = make_samples()[1]
    action = next(iter(sample.policy_target))
    changes = {
        'wrong_player': {'player_index': 1},
        'occupied': {'policy_target': {GameAction(2, (0, 0)): 1.0}},
        'wrong_action_player': {'policy_target': {GameAction(1, action.move): 1.0}},
        'empty_policy': {'policy_target': {}},
        'negative': {'policy_target': {action: -1.0}},
        'nan_policy': {'policy_target': {action: float('nan')}},
        'unnormalized': {'policy_target': {action: 0.5}},
        'nan_outcome': {'outcome': float('nan')},
        'out_of_range_outcome': {'outcome': 1.1},
        'terminal': {'state': GameState(np.ones((BOARD_SIZE, BOARD_SIZE)))},
        'board_size': {'state': GameState(np.zeros((3, 3)))},
    }
    with pytest.raises(ValueError):
        GameSearchSampleEncoder().encode(replace(sample, **changes[failure]))


def test_integer_observation_dtype_is_rejected():
    with pytest.raises(ValueError, match='floating-point'):
        GameSearchSampleEncoder().encode_batch(make_samples(), dtype=torch.int64)


def test_encoded_connect6_samples_update_both_model_heads():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(543)
        model = build_model('alphazero', 'feedforward')
    batch = GameSearchSampleEncoder().encode_batch(make_samples())
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    targets = batch.policy_targets.clone()
    learner = SearchBatchLearner(model)
    metrics = learner.update(batch)
    assert metrics['updated'] == 1.0
    assert metrics['batch_size'] == 4.0
    assert all(np.isfinite(value) for value in metrics.values())
    for role in ("policy", "value"):
        assert any(
            not torch.equal(tensor, before[f"models.{role}.{name}"])
            for name, tensor in model.models[role].state_dict().items()
        )
    torch.testing.assert_close(batch.policy_targets, targets, rtol=0, atol=0)
