# builtin

# external
import numpy as np
import pytest
import torch

# internal
from src.game.agent import GameAgent
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM
from src.game.elements import GameState
from src.game.models import GameLinearModel, GameObservationEncoder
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
    assert observations.sum().item() == 4


def test_combined_model_heads_keep_batch_dimensions():
    model = GameLinearModel(policy=True, value=True, action_value=True)
    prediction = model(torch.zeros(3, MODEL_IN_DIM))
    assert prediction.policy_logits.shape == prediction.action_values.shape == (3, BOARD_SIZE ** 2)
    assert prediction.values.shape == (3,)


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
