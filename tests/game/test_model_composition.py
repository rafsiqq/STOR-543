# builtin

# external
import pytest
import torch

# internal
from src.game.constants import MODEL_IN_DIM
from src.game.models import build_from_spec, build_model, model_spec


@pytest.mark.parametrize("family", ["cnn", "feedforward", "resnet"])
@pytest.mark.parametrize("role,field", [("policy", "policy_logits"), ("value", "values")])
def test_actor_critic_branches_have_independent_parameters_and_gradients(family, role, field):
    model = build_model("actor_critic", family)
    actor = list(model.models["policy"].parameters())
    critic = list(model.models["value"].parameters())
    assert not set(map(id, actor)) & set(map(id, critic))
    assert not {p.data_ptr() for p in actor} & {p.data_ptr() for p in critic}
    assert len(list(model.parameters())) == len(actor) + len(critic)
    output = model(torch.randn(2, MODEL_IN_DIM))
    getattr(output, field).sum().backward()
    other = "value" if role == "policy" else "policy"
    assert all(p.grad is not None for p in model.models[role].parameters())
    assert all(p.grad is None for p in model.models[other].parameters())
    assert model.spec["shared_weights"] is False


def test_saved_spec_construction_does_not_read_yaml(monkeypatch):
    spec = model_spec("dqn", "feedforward")
    monkeypatch.setattr("src.game.models.construction.load_backbone_config", lambda family: pytest.fail("read YAML"))
    model = build_from_spec(spec, algorithm="dqn")
    assert model.spec == spec
    spec["backbone"]["hidden_dims"].append(4)
    assert model.spec["backbone"]["hidden_dims"] == [256, 128]
    with pytest.raises(ValueError, match="roles"):
        build_from_spec(model.spec, algorithm="actor_critic")
