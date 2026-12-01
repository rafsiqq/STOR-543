# builtin

# external
import pytest
import torch

# internal
from src.game.models import build_model
from src.game.train import GameTrainer, GameSelfPlayTrainer
from src.game.train.optimizer import configure_optimizer, DEFAULTS


@pytest.mark.parametrize("algorithm", list(DEFAULTS))
def test_default_optimizer_class_and_exact_parameter_ownership(algorithm):
    model = build_model(algorithm, "feedforward")
    options, spec = configure_optimizer(model, algorithm, None, None)
    optimizer = options["optimizer"]
    assert type(optimizer).__name__.lower() == DEFAULTS[algorithm][0]
    assert spec["lr"] == DEFAULTS[algorithm][1]
    assert {id(p) for group in optimizer.param_groups for p in group["params"]} == {id(p) for p in model.parameters()}


@pytest.mark.parametrize("config", [
    {"name": "rmsprop"}, {"learning_rate": 0}, {"learning_rate": float("nan")},
    {"weight_decay": -1}, {"learning_rate": True}, {"eps": 0},
    {"betas": [0.9, 1]}, {"extra": 1}, [],
])
def test_invalid_optimizer_settings(config):
    with pytest.raises(ValueError, match="optimizer"):
        configure_optimizer(build_model("dqn", "feedforward"), "dqn", config, {})


@pytest.mark.parametrize("config", [{"name": "adam"}, {"momentum": 0.1}, {"weight_decay": 0.1}])
def test_trace_restrictions(config):
    with pytest.raises(ValueError, match="plain SGD"):
        configure_optimizer(build_model("td_lambda", "feedforward"), "td_lambda", config, {})


def test_duplicates_rejected_before_training(tmp_path):
    with pytest.raises(ValueError, match="duplicated"):
        GameTrainer(str(tmp_path), "dqn", model="feedforward", optimizer={}, learner_kwargs={"learning_rate": 0.01})


@pytest.mark.parametrize("algorithm", ["actor_critic", "dqn", "alphazero"])
def test_optimizer_state_and_settings_roundtrip(tmp_path, algorithm):
    options = dict(model="feedforward", optimizer={"name": "adam", "learning_rate": 0.0002}, seed=6, plot_metrics=False)
    trainer_type = GameSelfPlayTrainer if algorithm == "alphazero" else GameTrainer
    if algorithm == "alphazero":
        options.update(batch_size=2, search_kwargs={"max_simulations": 1})
    run = trainer_type(str(tmp_path), algorithm, **options)
    if algorithm == "alphazero":
        run.run_train_round()
    else:
        run.run_train_episode()
    run.save_results()
    restored = trainer_type(str(tmp_path), algorithm, **options, resume=True)
    assert restored.optimizer_spec == run.optimizer_spec
    assert restored.learner.optimizer.param_groups[0]["lr"] == 0.0002
    for key, value in run.learner.optimizer.state_dict()["state"].items():
        for name, tensor in value.items():
            torch.testing.assert_close(restored.learner.optimizer.state_dict()["state"][key][name], tensor)
    if algorithm == "dqn":
        owned = {id(p) for group in run.learner.optimizer.param_groups for p in group["params"]}
        assert not owned & {id(p) for p in run.learner.target_model.parameters()}
    with pytest.raises(ValueError, match="configuration"):
        trainer_type(str(tmp_path), algorithm, **(options | {"optimizer": {"name": "adam", "learning_rate": 0.001}}), resume=True)
