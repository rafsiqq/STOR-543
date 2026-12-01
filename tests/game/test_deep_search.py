# builtin
from copy import deepcopy

# external
import pytest
import torch

# internal
from src.game.constants import MODEL_IN_DIM, POLICY_OUT_DIM
from src.game.elements import GameAction, GameState
from src.game.environment import GameSimulator
from src.game.models import build_model
from src.game.plan.mcts_adapter import Connect6MCTSAdapter
from src.rl.experience import SearchBatch
from src.rl.learn import SearchBatchLearner


@pytest.mark.parametrize("family", ["cnn", "feedforward", "resnet"])
def test_search_adapter_and_batch_update_with_independent_roles(family):
    model = build_model("alphazero", family)
    before = deepcopy(model.state_dict())
    state = GameSimulator().transition(GameState(), GameAction(1, (0, 0))).next_state
    player_one = Connect6MCTSAdapter(1, model).evaluate(state)
    player_two = Connect6MCTSAdapter(2, model).evaluate(state)
    assert player_one.value == -player_two.value
    assert sum(player_one.priors.values()) == pytest.approx(1)
    assert GameAction(2, (0, 0)) not in player_one.priors
    assert all(p.grad is None for p in model.parameters())
    masks = torch.ones(2, POLICY_OUT_DIM, dtype=torch.bool)
    masks[:, 0] = False
    targets = torch.zeros(2, POLICY_OUT_DIM)
    targets[:, 1] = 1
    batch = SearchBatch(torch.randn(2, MODEL_IN_DIM), masks, targets, torch.ones(2))
    metrics = SearchBatchLearner(model).update(batch)
    assert metrics["updated"] == 1
    for role in ("policy", "value"):
        assert any(
            not torch.equal(parameter, before[f"models.{role}.{name}"])
            for name, parameter in model.models[role].state_dict().items()
        )
