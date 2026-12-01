# builtin
from pathlib import Path

# external
import pytest
import torch
import yaml
from fastapi.testclient import TestClient

# internal
from scripts.evaluate import evaluate
from scripts.train import load_config, main
from src.display.methods import load_methods
from src.display.server import create_app
from src.game.agent import GameAgent
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM
from src.game.elements import GameAction
from src.game.models import GameResidualModel, build_model, model_spec, spec_options
from src.game.models.planes import board_planes
from src.game.train import GameSelfPlayTrainer, GameTrainer
from src.rl.experience import Decision


CELLS = BOARD_SIZE * BOARD_SIZE
SMALL = {"architecture": "resnet", "channels": 8, "blocks": 1}
MOVES = [(0, 0), (2, 0), (2, 1), (0, 1), (0, 2), (2, 2),
         (4, 0), (0, 3), (0, 4), (4, 1), (4, 2), (0, 5)]


@pytest.fixture
def scripted(monkeypatch):
    def act(self, state, *, mode="collect"):
        return Decision(GameAction(state.get_player_index(), MOVES[int((state.board != 0).sum())]))
    monkeypatch.setattr(GameAgent, "act", act)


def test_board_planes_keep_row_major_cells_and_broadcast_turn_flags():
    observations = torch.zeros(2, MODEL_IN_DIM)
    row, col = 4, 7
    observations[0, row * BOARD_SIZE + col] = 1
    observations[1, CELLS + row * BOARD_SIZE + col] = 1
    observations[0, -2] = observations[1, -1] = 1
    planes = board_planes(observations)
    assert planes.shape == (2, 4, BOARD_SIZE, BOARD_SIZE)
    assert planes[0, 0, row, col] == planes[1, 1, row, col] == 1
    assert planes[:, :2].sum() == 2
    assert planes[0, 2].all() and not planes[0, 3].any()
    assert planes[1, 3].all() and not planes[1, 2].any()
    with pytest.raises(ValueError):
        board_planes(torch.zeros(1, MODEL_IN_DIM - 1))


def test_heads_keep_batch_dimensions_and_bound_values():
    model = GameResidualModel(policy=True, value=True, action_value=True, channels=8, blocks=1)
    prediction = model(torch.rand(3, MODEL_IN_DIM))
    assert prediction.policy_logits.shape == prediction.action_values.shape == (3, CELLS)
    assert prediction.values.shape == (3,)
    assert prediction.values.abs().max() <= 1
    partial = GameResidualModel(action_value=True, channels=8, blocks=1)(torch.zeros(1, MODEL_IN_DIM))
    assert partial.policy_logits is None and partial.values is None


@pytest.mark.parametrize("head", ["policy_head", "q_head"])
def test_spatial_heads_preserve_row_major_action_indices(head):
    model = GameResidualModel(policy=True, action_value=True, channels=8, blocks=1)
    layer = getattr(model, head)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
        layer.weight[0, 0, 0, 0] = 1
    row, col = 4, 7
    features = torch.zeros(1, 8, BOARD_SIZE, BOARD_SIZE)
    features[0, 0, row, col] = 1
    assert layer(features).flatten(1)[0].argmax().item() == row * BOARD_SIZE + col


def test_outputs_do_not_depend_on_other_samples_in_the_batch():
    model = GameResidualModel(policy=True, value=True, channels=8, blocks=2)
    model.train()
    observations = torch.rand(4, MODEL_IN_DIM)
    together = model(observations)
    alone = model(observations[:1])
    torch.testing.assert_close(together.policy_logits[:1], alone.policy_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(together.values[:1], alone.values, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("arguments", [
    {"channels": 0}, {"blocks": 0}, {"channels": 8.0}, {},
])
def test_invalid_model_arguments_rejected(arguments):
    with pytest.raises(ValueError):
        GameResidualModel(**({"policy": True} if arguments else {}), **arguments)


def test_resnet_spec_records_sizes_and_round_trips_through_spec_options():
    spec = model_spec("actor_critic", **SMALL)
    assert spec == {
        "architecture": "resnet", "board_size": BOARD_SIZE, "observation": "own_opponent_v1",
        "heads": ["policy", "value"], "channels": 8, "blocks": 1,
    }
    assert model_spec("sarsa", architecture="resnet")["channels"] == 32
    assert model_spec("actor_critic", **spec_options(spec)) == spec
    assert spec_options(model_spec("dqn")) == {"architecture": "conv_q"}
    assert isinstance(build_model("dqn", **SMALL), GameResidualModel)


@pytest.mark.parametrize("algorithm, options", [
    ("actor_critic", {"architecture": "transformer"}),
    ("actor_critic", {"architecture": "conv_q"}),
    ("actor_critic", {"architecture": "resnet", "depth": 2}),
    ("actor_critic", {"architecture": "resnet", "channels": 0}),
    ("actor_critic", {"architecture": "linear", "channels": 8}),
    ("sarsa", {"channels": 8}),
])
def test_invalid_architecture_options_rejected(algorithm, options):
    with pytest.raises(ValueError):
        model_spec(algorithm, **options)


def test_spec_options_rejects_non_mapping_specs():
    with pytest.raises(ValueError):
        spec_options(["resnet"])


@pytest.mark.parametrize("algorithm", ["actor_critic", "sarsa", "td_lambda", "sarsa_lambda", "dqn"])
def test_every_online_algorithm_trains_and_resumes_with_a_resnet(tmp_path, scripted, algorithm):
    output = str(tmp_path / algorithm)
    trainer = GameTrainer(output, algorithm, seed=4, plot_metrics=False, model_kwargs=SMALL)
    assert isinstance(trainer.learner.model, GameResidualModel)
    trainer.run_train_episode()
    trainer.save_results()
    resumed = GameTrainer(output, algorithm, seed=9, plot_metrics=False, model_kwargs=SMALL, resume=True)
    for name, value in trainer.learner.model.state_dict().items():
        torch.testing.assert_close(resumed.learner.model.state_dict()[name], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match="does not match"):
        GameTrainer(output, algorithm, plot_metrics=False, resume=True)
    with pytest.raises(ValueError, match="does not match"):
        GameTrainer(output, algorithm, plot_metrics=False, resume=True, model_kwargs=SMALL | {"blocks": 2})


def test_self_play_trains_and_resumes_with_a_resnet(tmp_path):
    options = {
        "seed": 543, "batch_size": 4, "updates_per_round": 1, "model_kwargs": SMALL,
        "search_kwargs": {"max_simulations": 2}, "replay_kwargs": {"capacity": 512, "min_size": 4},
    }
    trainer = GameSelfPlayTrainer(tmp_path, **options)
    assert isinstance(trainer.learner.model, GameResidualModel)
    trainer.run_train_round()
    assert trainer.learner_updates == 1
    trainer.save_results()
    resumed = GameSelfPlayTrainer(tmp_path, **options, resume=True)
    assert resumed.completed_rounds == 1
    with pytest.raises(ValueError, match="does not match"):
        GameSelfPlayTrainer(tmp_path, **(options | {"model_kwargs": None}), resume=True)


def test_web_routes_and_evaluation_rebuild_the_checkpoint_architecture(tmp_path):
    routes = tmp_path / "routes"
    routes.mkdir()
    GameTrainer(str(tmp_path / "dqn"), "dqn", plot_metrics=False, model_kwargs=SMALL).save_results()
    GameTrainer(str(tmp_path / "actor"), "actor_critic", plot_metrics=False, model_kwargs=SMALL).save_results()
    GameSelfPlayTrainer(
        tmp_path / "search", batch_size=4, model_kwargs=SMALL,
        search_kwargs={"max_simulations": 1}, replay_kwargs={"capacity": 8},
    ).save_results()
    for id, algorithm in [("dqn", "dqn"), ("actor", "actor_critic"), ("search", "alphazero")]:
        (routes / f"{id}.yaml").write_text(yaml.safe_dump({
            "id": id, "name": id, "run_dir": str(tmp_path / id), "algorithm": algorithm,
            "board_sizes": [BOARD_SIZE],
        }), encoding="utf-8")
    methods = load_methods(routes)
    assert set(methods) == {"dqn", "actor", "search"}
    assert isinstance(methods["dqn"].agent.model, GameResidualModel)
    board = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    with TestClient(create_app(routes)) as client:
        for id in methods:
            action = client.post(f"/api/move/{id}", json={
                "board": board, "current_player": 1, "stones_left": 1,
            }).json()["action"]
            assert 0 <= action < CELLS
    assert sum(evaluate(tmp_path / "dqn" / "checkpoint.pt", games=2).values()) == 2


def test_example_resnet_config_builds_a_resnet(tmp_path):
    path = Path(__file__).resolve().parents[2] / "configs" / "train" / "one_step_actor_critic.yaml"
    kwargs, episodes = load_config(path)
    kwargs["save_path"] = str(tmp_path / "run")
    kwargs["model"] = "resnet"
    trainer = GameTrainer(**kwargs)
    assert episodes > 0
    assert trainer.learner.model.spec["family"] == "resnet"


def test_yaml_cli_trains_one_resnet_episode_and_rejects_bad_model_options(tmp_path, scripted, capsys):
    output = tmp_path / "run"
    path = tmp_path / "training.yaml"
    config = {
        "save_path": str(output), "algorithm": "sarsa", "num_episodes": 1,
        "plot_metrics": False, "model_kwargs": SMALL,
    }
    path.write_text(yaml.safe_dump(config))
    main([str(path)])
    checkpoint = torch.load(output / "checkpoint.pt", weights_only=True)
    assert checkpoint["metadata"]["model_spec"]["architecture"] == "resnet"
    for bad in ([], {"architecture": "transformer"}):
        path.write_text(yaml.safe_dump(config | {"save_path": str(tmp_path / "bad"), "model_kwargs": bad}))
        with pytest.raises(SystemExit):
            main([str(path)])
    capsys.readouterr()
