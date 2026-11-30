# builtin
from copy import deepcopy
from pathlib import Path

# external
import numpy as np
import pytest
import torch
import yaml
from fastapi.testclient import TestClient

# internal
from scripts.evaluate import evaluate, main as evaluate_main
from scripts.train import load_config, main
from src.display.server import create_app
from src.game.agent import GameAgent
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM
from src.game.elements import GameAction, GameState
from src.game.models import GameConvPolicyQModel, build_model, model_spec, spec_options
from src.game.train import GameTrainer
from src.rl.agent.selection import KLENTSampling
from src.rl.experience import Decision
from src.rl.learn import KLENT


MOVES = [(0, 0), (2, 0), (2, 1), (0, 1), (0, 2), (2, 2),
         (4, 0), (0, 3), (0, 4), (4, 1), (4, 2), (0, 5)]


@pytest.fixture
def scripted(monkeypatch):
    def act(self, state, *, mode="collect"):
        return Decision(GameAction(state.get_player_index(), MOVES[int((state.board != 0).sum())]))
    monkeypatch.setattr(GameAgent, "act", act)


def trainer(path, **options):
    return GameTrainer(str(path), "klent", **({"seed": 3, "plot_metrics": False} | options))


def test_model_spec_and_heads():
    assert model_spec("klent") == {
        "architecture": "conv_policy_q",
        "board_size": BOARD_SIZE,
        "observation": "own_opponent_next_turn_v1",
        "input_dim": MODEL_IN_DIM,
        "heads": ["policy", "action_value"],
        "channels": 32,
        "layers": 4,
    }
    model = build_model("klent")
    assert isinstance(model, GameConvPolicyQModel)
    prediction = model(torch.zeros(3, MODEL_IN_DIM))
    assert prediction.policy_logits.shape == prediction.action_values.shape == (3, BOARD_SIZE ** 2)
    assert prediction.values is None


def test_model_capacity_matches_the_dqn_trunk():
    klent, dqn = build_model("klent"), build_model("dqn")
    assert [p.shape for p in klent.trunk.parameters()] == [p.shape for p in dqn.trunk.parameters()]


@pytest.mark.parametrize("options", [
    {},
    {"architecture": "linear"},
    {"architecture": "resnet", "channels": 8, "blocks": 1},
    {"architecture": "restnet", "channels": 8, "blocks": 1, "layers": 1, "attention_heads": 2},
])
def test_architectures_train_resume_and_load_routes(tmp_path, scripted, options):
    output = tmp_path / "run"
    kwargs = {"model_kwargs": options, "learner_kwargs": {"buffer_size": 12, "batch_size": 6}}
    built = trainer(output, **kwargs)
    built.run_train_episode()
    assert built.learner_updates == 1
    built.save_results()
    resumed = trainer(output, resume=True, **kwargs)
    assert model_spec("klent", **spec_options(built.model_spec)) == built.model_spec
    for name, value in built.learner.model.state_dict().items():
        torch.testing.assert_close(resumed.learner.model.state_dict()[name], value, rtol=0, atol=0)
    routes = tmp_path / "routes"
    routes.mkdir()
    (routes / "klent.yaml").write_text(yaml.safe_dump({
        "id": "klent", "name": "KLENT", "run_dir": str(output), "algorithm": "klent",
        "board_sizes": [BOARD_SIZE],
    }), encoding="utf-8")
    with TestClient(create_app(routes)) as client:
        methods = client.get("/api/methods").json()
        method = next(method for method in methods if method["id"] == "klent")
        assert method["method"] == "KLENT"
        assert method["network"] == {
            "conv_policy_q": "Convolutional", "linear": "Linear", "resnet": "ResNet", "restnet": "ResTNet",
        }[built.model_spec["architecture"]]
    assert sum(evaluate(built.checkpoint_path, games=2).values()) == 2


def test_example_config_constructs_klent_with_shared_regularization(tmp_path):
    config_path = Path(__file__).resolve().parents[2] / "configs" / "train" / "klent.yaml"
    kwargs, episodes = load_config(config_path)
    kwargs["save_path"] = str(tmp_path / "run")
    built = GameTrainer(**kwargs)
    assert episodes > 0
    assert isinstance(built.learner, KLENT)
    assert isinstance(built.collector.agent.strategy, KLENTSampling)
    assert built.collector.agent.model is built.learner.model
    assert (built.learner.alpha, built.learner.beta) == (0.03, 0.1)
    assert built.learner.return_lambda == pytest.approx(np.exp(-1 / 8))
    assert built.learner.discount == 1.0


def test_regularization_is_configured_once(tmp_path):
    with pytest.raises(TypeError, match="alpha"):
        GameTrainer(str(tmp_path), "klent", learner_kwargs={"alpha": 0.5})


def test_sampler_seed_is_independent(tmp_path):
    built = trainer(tmp_path / "seeded", seed=4)
    assert torch.equal(built.learner.sampler.get_state(), torch.Generator().manual_seed(5).get_state())


def test_returns_credit_each_player_with_its_own_outcome(tmp_path, scripted):
    built = trainer(tmp_path / "run", learner_kwargs={"return_lambda": 1.0, "buffer_size": 100})
    metrics = built.run_train_episode()
    assert metrics["episode_length"] == 12
    assert built.learner_updates == 0
    assert built.learner._buffered == 12
    actions = torch.cat(built.learner._buffer["action_indices"]).tolist()
    returns = torch.cat(built.learner._buffer["returns"]).tolist()
    credit = dict(zip(actions, returns))
    for index, (row, col) in enumerate(MOVES):
        winner_move = index in (0, 3, 4, 7, 8, 11)
        assert credit[row * BOARD_SIZE + col] == (1.0 if winner_move else -1.0)


def test_fits_once_at_episode_end_when_the_buffer_fills(tmp_path, scripted):
    built = trainer(tmp_path / "run", learner_kwargs={"buffer_size": 12, "batch_size": 4})
    before = deepcopy(built.learner.model.state_dict())
    built.run_train_episode()
    assert built.learner_updates == 1
    assert built.learner._buffered == 0
    assert built.learner._gradient_steps == 3
    assert any(not torch.equal(value, before[name]) for name, value in built.learner.model.state_dict().items())
    built.run_train_episode()
    assert built.learner_updates == 2
    assert built.completed_episodes == 2


def test_checkpoint_resume_matches_uninterrupted_training(tmp_path, scripted):
    output = tmp_path / "resume"
    options = {"seed": 7, "learner_kwargs": {"buffer_size": 20, "batch_size": 4}}
    control = trainer(output, **options)
    control.run_train_episode()
    control.save_results()
    control.run_train_episode()

    resumed = trainer(output, **{**options, "seed": 99, "resume": True})
    assert resumed.learner._buffered == 12
    resumed.run_train_episode()
    assert resumed.learner_updates == control.learner_updates == 1
    assert resumed.learner._gradient_steps == control.learner._gradient_steps
    assert torch.equal(resumed.learner.sampler.get_state(), control.learner.sampler.get_state())
    assert resumed.logger.state_dict() == control.logger.state_dict()
    for name, value in control.learner.model.state_dict().items():
        torch.testing.assert_close(resumed.learner.model.state_dict()[name], value, rtol=0, atol=0)


def test_resume_rejects_changed_regularization(tmp_path, scripted):
    output = tmp_path / "changed"
    first = trainer(output)
    first.run_train_episode()
    first.save_results()
    with pytest.raises(ValueError, match="alpha and beta"):
        trainer(output, resume=True, strategy_kwargs={"alpha": 0.5})


def test_unscripted_self_play_episode_collects_and_fits(tmp_path):
    built = trainer(tmp_path / "live", learner_kwargs={"buffer_size": 1, "batch_size": 64})
    metrics = built.run_train_episode()
    assert built.collector.environment.is_episode_over()
    assert built.learner_updates == 1
    assert built.learner._buffered == 0
    assert built.learner._open == {}
    assert built.learner._gradient_steps == -(-metrics["episode_length"] // 64)


def test_yaml_cli_trains_and_saves_one_episode(tmp_path, scripted):
    output = tmp_path / "run"
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump({
        "save_path": str(output), "algorithm": "klent", "num_episodes": 1, "plot_metrics": False,
        "learner_kwargs": {"buffer_size": 12, "batch_size": 6},
    }))
    main([str(path)])
    checkpoint = torch.load(output / "checkpoint.pt", weights_only=True)
    assert checkpoint["completed_episodes"] == 1
    assert checkpoint["learner_updates"] == 1
    assert checkpoint["metadata"]["model_spec"] == model_spec("klent")
    assert (output / "logs" / "policy_loss.csv").is_file()


def make_checkpoint(path, algorithm="klent"):
    built = GameTrainer(str(path), algorithm, plot_metrics=False)
    with torch.no_grad():
        for parameter in built.learner.model.parameters():
            parameter.zero_()
    built.save_results()
    return built.checkpoint_path


def test_evaluate_plays_klent_from_both_seats(tmp_path):
    results = evaluate(make_checkpoint(tmp_path / "klent"), games=2, seed=5, algorithm="klent")
    assert sum(results.values()) == 2
    assert set(results) == {"wins", "draws", "losses"}


def test_evaluate_rejects_mismatched_checkpoints(tmp_path):
    klent = make_checkpoint(tmp_path / "klent")
    dqn = make_checkpoint(tmp_path / "dqn", algorithm="dqn")
    with pytest.raises(ValueError, match="compatible DQN"):
        evaluate(klent, games=2, algorithm="dqn")
    with pytest.raises(ValueError, match="compatible KLENT"):
        evaluate(dqn, games=2, algorithm="klent")
    with pytest.raises(ValueError, match="algorithm"):
        evaluate(klent, games=2, algorithm="unknown")


def test_evaluate_cli_accepts_explicit_algorithm(tmp_path, capsys):
    checkpoint = make_checkpoint(tmp_path / "klent")
    evaluate_main(["--checkpoint", str(checkpoint), "--algorithm", "klent", "--games", "2"])
    assert "games=2" in capsys.readouterr().out


@pytest.mark.parametrize("player", [1, -1])
def test_route_suggests_greedy_legal_policy_moves(tmp_path, player):
    run_dir = tmp_path / "klent"
    make_checkpoint(run_dir)
    routes = tmp_path / "routes"
    routes.mkdir()
    (routes / "klent.yaml").write_text(yaml.safe_dump({
        "id": "klent", "name": "KLENT", "run_dir": str(run_dir), "algorithm": "klent",
        "board_sizes": [BOARD_SIZE],
    }), encoding="utf-8")
    board = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    board[0][0] = 1
    if player == 1:
        board[0][1:3] = [-1, -1]
    with TestClient(create_app(routes)) as client:
        assert any(method["id"] == "klent" for method in client.get("/api/methods").json())
        for _ in range(2):
            response = client.post("/api/move/klent", json={
                "board": board, "current_player": player, "stones_left": 2 if player == -1 else 1,
            })
            assert response.status_code == 200, response.text
            assert response.json() == {"action": 1 if player == -1 else 3}


def test_agent_with_klent_sampling_acts_legally_without_gradients():
    board = np.zeros((BOARD_SIZE, BOARD_SIZE))
    board[0, 0] = 1
    state = GameState(board)
    model = build_model("klent")
    agent = GameAgent(model, KLENTSampling(), generator=torch.Generator().manual_seed(543))
    decision = agent.act(state)
    assert decision.action_taken in state.get_valid_actions()
    assert decision.action_taken.player_index == 2
    assert np.isfinite(decision.log_probability)
    assert all(parameter.grad is None for parameter in model.parameters())
