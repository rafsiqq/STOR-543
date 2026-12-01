# builtin

# external
import numpy as np
import pytest
import torch

# internal
from src.game.agent import GameAgent
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM
from src.game.elements import GameState
from src.game.models import GameObservationEncoder, build_from_spec, build_model, model_spec
from src.game.models.specification import ROLES, resolved_spec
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
    model = build_from_spec(resolved_spec(ROLES, "feedforward", {"hidden_dims": [8], "activation": "relu"}))
    prediction = model(torch.zeros(3, MODEL_IN_DIM))
    assert prediction.policy_logits.shape == prediction.action_values.shape == (3, BOARD_SIZE ** 2)
    assert prediction.values.shape == (3,)


def test_dqn_convolutional_model_preserves_row_major_action_indices():
    model = build_model("dqn", "cnn")
    branch = model.models["action_value"]
    convolutions = [layer for layer in branch.backbone.layers if isinstance(layer, torch.nn.Conv2d)]
    with torch.no_grad():
        for layer in convolutions:
            layer.weight.zero_()
            layer.bias.zero_()
            layer.weight[0, 0, 1, 1] = 1
        branch.head[0].weight.zero_()
        branch.head[0].bias.zero_()
        branch.head[0].weight[0, 0, 0, 0] = 1
    observation = torch.zeros(1, MODEL_IN_DIM)
    row, col = 4, 7
    observation[0, row * BOARD_SIZE + col] = 1
    prediction = model(observation)
    assert prediction.action_values.shape == (1, BOARD_SIZE ** 2)
    assert prediction.action_values[0].argmax().item() == row * BOARD_SIZE + col
    assert prediction.action_values[0, row * BOARD_SIZE + col].item() == 1


@pytest.mark.parametrize("family", ["cnn", "feedforward"])
def test_method_specs_use_selected_family_and_required_roles(family):
    expected_roles = {
        "actor_critic": ["policy", "value"], "alphazero": ["policy", "value"],
        "sarsa": ["action_value"], "dqn": ["action_value"],
        "td_lambda": ["value"], "sarsa_lambda": ["action_value"],
    }
    for algorithm, roles in expected_roles.items():
        spec = model_spec(algorithm, family)
        assert spec["family"] == family
        assert spec["roles"] == roles
        assert spec["shared_weights"] is False


def test_agent_masks_illegal_actions_and_restores_module_mode():
    board = np.zeros((BOARD_SIZE, BOARD_SIZE))
    board[0, 0] = 1
    model = build_model("actor_critic", "feedforward")
    with torch.no_grad():
        model.models["policy"].head.weight.zero_()
        model.models["policy"].head.bias.zero_()
        model.models["policy"].head.bias[0] = 100
        model.models["policy"].head.bias[1] = 5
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
    model = build_model("td_lambda", "feedforward")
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
    model = build_from_spec(resolved_spec(["policy", "action_value"], "feedforward", {"hidden_dims": [8], "activation": "relu"}))
    agent = GameAgent(model, strategy, generator=torch.Generator().manual_seed(543))
    decision = agent.act(state)
    assert decision.action_taken in state.get_valid_actions()
    assert decision.action_taken.player_index == 2
    assert all(parameter.grad is None for parameter in model.parameters())
