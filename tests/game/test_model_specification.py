# builtin

# external
import pytest

# internal
from src.game.models.specification import required_roles, resolved_spec, validate_spec


def test_method_roles_include_dqn_and_search():
    assert required_roles("dqn") == ("action_value",)
    assert required_roles("alphazero") == required_roles("actor_critic") == ("policy", "value")
    assert required_roles("td_lambda") == ("value",)
    for algorithm in ("sarsa", "sarsa_lambda"):
        assert required_roles(algorithm) == ("action_value",)
    with pytest.raises(ValueError, match="algorithm"):
        required_roles("missing")


def test_specification_round_trip_and_role_validation():
    spec = resolved_spec(["policy", "value"], "feedforward", {"hidden_dims": [8], "activation": "relu"})
    assert validate_spec(spec, algorithm="actor_critic") == spec
    assert spec["shared_weights"] is False
    with pytest.raises(ValueError, match="roles"):
        validate_spec(spec, algorithm="dqn")
    for roles in ([], ["q"], ["value", "value"], "value"):
        with pytest.raises(ValueError, match="roles"):
            resolved_spec(roles, "feedforward", {"hidden_dims": [8], "activation": "relu"})


@pytest.mark.parametrize("changes", [{"version": 0}, {"board_size": 9}, {"shared_weights": True}, {"extra": 1}])
def test_incompatible_specifications_rejected(changes):
    spec = resolved_spec(["value"], "cnn", {"channels": [4], "activation": "relu", "kernel_size": 3})
    with pytest.raises(ValueError, match="[Ii]ncompatible"):
        validate_spec(spec | changes)
    with pytest.raises(ValueError, match="legacy"):
        validate_spec({"architecture": "linear"})
