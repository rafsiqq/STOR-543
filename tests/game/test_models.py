# builtin

# external
import numpy as np
import pytest
import torch

# internal
from src.game.agent import GameAgent
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM
from src.game.elements import GameState
from src.game.models import GameConvQModel, GameLinearModel, GameObservationEncoder, model_spec
from src.rl.agent.selection import EpsilonGreedy, PolicySampling, UniformRandom


def test_encoding_is_player_relative_and_has_no_empty_fraction():
    board = np.zeros((BOARD_SIZE, BOARD_SIZE))
    board[0, 0], board[0, 1] = 1, 2
    state = GameState(board)
    observations = GameObservationEncoder().encode_batch([state, state], player_indices=[1, 2])
    cells = BOARD_SIZE ** 2
    assert observations.shape == (2, MODEL_IN_DIM)
    assert observations.dtype == torch.float32
    assert observations[0, 0] == observations[0, cells + 1] == 1
    assert observations[1, 1] == observations[1, cells] == 1
    assert observations[:, :2 * cells].sum().item() == 4
    assert observations[:, -2:].tolist() == [[1, 0], [0, 1]]


@pytest.mark.parametrize("stones, next_player", [(0, 2), (1, 2), (2, 1), (3, 1), (4, 2), (5, 2)])
def test_encoding_next_turn_flags_follow_two_move_turns(stones, next_player):
    board = np.zeros((BOARD_SIZE, BOARD_SIZE))
    board.flat[:stones] = [1, 2, 2, 1, 1][:stones]
    state = GameState(board)
    encoder = GameObservationEncoder()
    observations = encoder.encode_batch([state, state], player_indices=[1, 2])
    assert observations[:, -2:].tolist() == [
        [next_player == 1, next_player == 2],
        [next_player == 2, next_player == 1],
    ]
    assert torch.equal(encoder.encode(state), observations[state.get_player_index() - 1:state.get_player_index()])


def test_encoding_has_no_next_turn_for_terminal_states():
    state = GameState(np.ones((BOARD_SIZE, BOARD_SIZE)))
    observations = GameObservationEncoder().encode_batch([state, state], player_indices=[1, 2])
    assert observations[:, -2:].tolist() == [[0, 0], [0, 0]]


def test_encoding_empty_batch_includes_next_turn_dimensions():
    observations = GameObservationEncoder().encode_batch([])
    assert observations.shape == (0, 2 * BOARD_SIZE ** 2 + 2)


def test_combined_model_heads_keep_batch_dimensions():
    model = GameLinearModel(policy=True, value=True, action_value=True)
    prediction = model(torch.zeros(3, MODEL_IN_DIM))
    assert prediction.policy_logits.shape == prediction.action_values.shape == (3, BOARD_SIZE ** 2)
    assert prediction.values.shape == (3,)


def test_dqn_convolutional_model_preserves_row_major_action_indices():
    model = GameConvQModel()
    convolutions = [layer for layer in model.trunk if isinstance(layer, torch.nn.Conv2d)]
    with torch.no_grad():
        for layer in convolutions:
            layer.weight.zero_()
            layer.bias.zero_()
            layer.weight[0, 0, 1, 1] = 1
        model.output.weight.zero_()
        model.output.bias.zero_()
        model.output.weight[0, 0, 0, 0] = 1
    observation = torch.zeros(1, MODEL_IN_DIM)
    row, col = 4, 7
    observation[0, row * BOARD_SIZE + col] = 1
    prediction = model(observation)
    assert prediction.action_values.shape == (1, BOARD_SIZE ** 2)
    assert prediction.action_values[0].argmax().item() == row * BOARD_SIZE + col
    assert prediction.action_values[0, row * BOARD_SIZE + col].item() == 1


def test_dqn_model_spec_is_distinct_and_existing_specs_stay_linear():
    assert model_spec("dqn") == {
        "architecture": "conv_q",
        "board_size": BOARD_SIZE,
        "observation": "own_opponent_v1",
        "heads": ["action_value"],
        "channels": 32,
        "layers": 4,
    }
    expected_heads = {
        "actor_critic": ["policy", "value"],
        "sarsa": ["action_value"],
        "td_lambda": ["value"],
        "sarsa_lambda": ["action_value"],
    }
    for algorithm, heads in expected_heads.items():
        assert model_spec(algorithm) == {
            "architecture": "linear",
            "board_size": BOARD_SIZE,
            "observation": "own_opponent_v1",
            "heads": heads,
        }


def test_agent_masks_illegal_actions_and_restores_module_mode():
    board = np.zeros((BOARD_SIZE, BOARD_SIZE))
    board[0, 0] = 1
    model = GameLinearModel(policy=True, value=True)
    with torch.no_grad():
        model.policy_head.weight.zero_()
        model.policy_head.bias.zero_()
        model.policy_head.bias[0] = 100
        model.policy_head.bias[1] = 5
    agent = GameAgent(model, PolicySampling(), generator=torch.Generator().manual_seed(5))
    decision = agent.act(GameState(board), mode="evaluate")
    assert decision.action_taken.flattened_index() == 1
    assert decision.action_taken.player_index == 2
    assert model.training
    collected = agent.act(GameState(board))
    assert isinstance(collected.log_probability, float)
    assert isinstance(collected.value, float)
    assert all(parameter.grad is None for parameter in model.parameters())
    with pytest.raises(ValueError, match="terminal"):
        agent.act(GameState(np.ones((BOARD_SIZE, BOARD_SIZE))))


def test_value_only_agent_uses_a_fixed_uniform_behavior_policy():
    state = GameState()
    model = GameLinearModel(value=True)
    agent = GameAgent(model, UniformRandom(), generator=torch.Generator().manual_seed(10))
    for _ in range(5):
        decision = agent.act(state)
        assert decision.action_taken in state.get_valid_actions()
        assert decision.log_probability == pytest.approx(-np.log(BOARD_SIZE ** 2))
        assert isinstance(decision.value, float)


@pytest.mark.parametrize("strategy", [PolicySampling(), EpsilonGreedy(epsilon=0), EpsilonGreedy(epsilon=1)])
def test_selection_strategies_return_legal_actions_without_retaining_gradients(strategy):
    board = np.zeros((BOARD_SIZE, BOARD_SIZE))
    board[0, 0] = 1
    state = GameState(board)
    model = GameLinearModel(policy=True, action_value=True)
    agent = GameAgent(model, strategy, generator=torch.Generator().manual_seed(543))
    decision = agent.act(state)
    assert decision.action_taken in state.get_valid_actions()
    assert decision.action_taken.player_index == 2
    assert all(parameter.grad is None for parameter in model.parameters())
