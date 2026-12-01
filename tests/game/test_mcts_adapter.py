# builtin

# external
import pytest
import torch

# internal
from src.game.elements import GameAction, GameState
from src.game.environment import GameSimulator
from src.game.models import build_from_spec, build_model
from src.game.models.specification import resolved_spec
from src.game.plan.mcts_adapter import Connect6MCTSAdapter


def make_model():
    model = build_model("alphazero", "feedforward", dtype=torch.float64)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.models["policy"].head.bias[0] = 1000
        model.models["policy"].head.bias[1] = torch.log(torch.tensor(3.0, dtype=torch.float64))
        model.models["value"].head.bias.fill_(0.6)
    return model


@pytest.mark.parametrize('reference_player, expected_value', [(1, -0.6), (2, 0.6)])
def test_adapter_masks_and_normalizes_priors_and_converts_value_perspective(reference_player, expected_value):
    model = make_model()
    state = GameSimulator().transition(GameState(), GameAction(1, (0, 0))).next_state
    result = Connect6MCTSAdapter(reference_player, model).evaluate(state)

    assert result.value == pytest.approx(expected_value)
    assert isinstance(result.value, float)
    assert set(result.priors) == set(state.get_valid_actions())
    assert sum(result.priors.values()) == pytest.approx(1.0)
    assert all(isinstance(value, float) and value >= 0 for value in result.priors.values())
    total_weight = state.board.size + 1
    assert result.priors[GameAction(2, (0, 1))] == pytest.approx(3 / total_weight)
    assert result.priors[GameAction(2, (0, 2))] == pytest.approx(1 / total_weight)


def test_adapter_uses_inference_settings_and_restores_module_modes():
    model = make_model()
    model.train()
    model.models["value"].head.eval()
    modes = [module.training for module in model.modules()]
    captured = []
    handle = model.register_forward_hook(
        lambda module, inputs, output: captured.append((
            module.training, torch.is_grad_enabled(), inputs[0].dtype, inputs[0].device,
            output.values.requires_grad,
        ))
    )
    try:
        Connect6MCTSAdapter(1, model).evaluate(GameState())
    finally:
        handle.remove()
    assert captured == [(False, False, torch.float64, next(model.parameters()).device, False)]
    assert [module.training for module in model.modules()] == modes


@pytest.mark.parametrize('heads', [{'policy': True}, {'value': True}])
def test_adapter_requires_both_heads_and_restores_mode_after_failure(heads):
    model = build_from_spec(resolved_spec(list(heads), "feedforward", {"hidden_dims": [8], "activation": "relu"}))
    with pytest.raises(ValueError, match='policy and value heads'):
        Connect6MCTSAdapter(1, model).evaluate(GameState())
    assert model.training
