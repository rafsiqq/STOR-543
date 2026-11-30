# builtin

# external
import pytest
import torch

# internal
from src.game.agent import GameAgent
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM
from src.game.elements import GameAction
from src.game.models import GameResTNetModel, GameResidualModel, build_model, model_spec, spec_options
from src.game.train import GameTrainer
from src.rl.experience import Decision


CELLS = BOARD_SIZE * BOARD_SIZE
SMALL = {"architecture": "restnet", "channels": 8, "blocks": 1, "layers": 1, "attention_heads": 2}
MOVES = [(0, 0), (2, 0), (2, 1), (0, 1), (0, 2), (2, 2),
         (4, 0), (0, 3), (0, 4), (4, 1), (4, 2), (0, 5)]


@pytest.fixture
def scripted(monkeypatch):
    def act(self, state, *, mode="collect"):
        return Decision(GameAction(state.get_player_index(), MOVES[int((state.board != 0).sum())]))
    monkeypatch.setattr(GameAgent, "act", act)


def small_model(**heads):
    return GameResTNetModel(**heads, channels=8, blocks=1, layers=1, attention_heads=2)


def test_heads_keep_batch_dimensions_and_bound_values():
    prediction = small_model(policy=True, value=True, action_value=True)(torch.rand(3, MODEL_IN_DIM))
    assert prediction.policy_logits.shape == prediction.action_values.shape == (3, CELLS)
    assert prediction.values.shape == (3,)
    assert prediction.values.abs().max() <= 1


def test_attention_output_is_added_to_the_residual_features():
    model = small_model(policy=True)
    observations = torch.rand(2, MODEL_IN_DIM)
    local = GameResidualModel.features(model, observations)
    tokens = local.flatten(2).transpose(1, 2)
    attended = model.transformer(tokens + model.positions).transpose(1, 2).reshape(local.shape)
    torch.testing.assert_close(model.features(observations), local + attended)


def test_position_embeddings_are_trained_and_change_the_output():
    model = small_model(policy=True)
    observations = torch.rand(1, MODEL_IN_DIM)
    before = model(observations).policy_logits
    before.sum().backward()
    assert model.positions.grad is not None and model.positions.grad.abs().sum() > 0
    with torch.no_grad():
        model.positions[0, 0] += 1
    assert not torch.allclose(model(observations).policy_logits, before)


def test_training_and_evaluation_modes_agree_and_samples_are_independent():
    model = small_model(policy=True, value=True)
    observations = torch.rand(4, MODEL_IN_DIM)
    model.train()
    training = model(observations)
    alone = model(observations[:1])
    model.eval()
    with torch.no_grad():
        evaluation = model(observations)
    torch.testing.assert_close(training.policy_logits, evaluation.policy_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(training.policy_logits[:1], alone.policy_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(training.values, evaluation.values, atol=1e-5, rtol=1e-5)


def test_spec_records_sizes_and_round_trips():
    spec = model_spec("actor_critic", **SMALL)
    assert spec["architecture"] == "restnet"
    assert {name: spec[name] for name in ("channels", "blocks", "layers", "attention_heads")} == {
        "channels": 8, "blocks": 1, "layers": 1, "attention_heads": 2,
    }
    assert model_spec("actor_critic", **spec_options(spec)) == spec
    assert model_spec("sarsa", architecture="restnet")["attention_heads"] == 4
    assert isinstance(build_model("dqn", **SMALL), GameResTNetModel)
    assert not isinstance(build_model("dqn", architecture="resnet"), GameResTNetModel)


@pytest.mark.parametrize("options", [
    {"channels": 8, "attention_heads": 3},
    {"layers": 0},
    {"depth": 1},
])
def test_invalid_options_rejected(options):
    with pytest.raises(ValueError):
        model_spec("actor_critic", architecture="restnet", **options)
    with pytest.raises(ValueError):
        model_spec("actor_critic", architecture="resnet", layers=1)


def test_model_rejects_channels_not_divisible_by_attention_heads():
    with pytest.raises(ValueError):
        GameResTNetModel(policy=True, channels=8, attention_heads=3)


@pytest.mark.parametrize("algorithm", ["actor_critic", "sarsa", "sarsa_lambda", "dqn"])
def test_online_algorithms_train_and_resume_with_a_restnet(tmp_path, scripted, algorithm):
    output = str(tmp_path / algorithm)
    trainer = GameTrainer(output, algorithm, seed=4, plot_metrics=False, model_kwargs=SMALL)
    assert isinstance(trainer.learner.model, GameResTNetModel)
    trainer.run_train_episode()
    trainer.save_results()
    resumed = GameTrainer(output, algorithm, seed=9, plot_metrics=False, model_kwargs=SMALL, resume=True)
    for name, value in trainer.learner.model.state_dict().items():
        torch.testing.assert_close(resumed.learner.model.state_dict()[name], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match="does not match"):
        GameTrainer(output, algorithm, plot_metrics=False, resume=True, model_kwargs=SMALL | {"layers": 2})
