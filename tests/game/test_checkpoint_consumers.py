# builtin

# external
import pytest
import torch
import yaml

# internal
from scripts.evaluate import evaluate
from src.display.methods import load_methods, RouteConfig
from src.game.constants import BOARD_SIZE
from src.game.train import GameTrainer, GameSelfPlayTrainer


@pytest.mark.parametrize("family", ["feedforward", "resnet"])
@pytest.mark.parametrize("algorithm", ["dqn", "double_dqn", "alphazero"])
def test_retained_milestone_loads_in_evaluation_and_display(tmp_path, monkeypatch, short_games, family, algorithm):
    trainer_type = GameSelfPlayTrainer if algorithm == "alphazero" else GameTrainer
    options = dict(model=family, checkpoint_episodes=[1], plot_metrics=False, seed=2)
    if algorithm == "alphazero":
        options.update(batch_size=2, search_kwargs={"max_simulations": 1})
    else:
        options["learner_kwargs"] = dict(batch_size=2, warmup_transitions=2, buffer_capacity=32)
    if algorithm == "double_dqn":
        options["learner_kwargs"].update(double_q=True, target_clip=1.0)
        algorithm = "dqn"
    run = trainer_type(str(tmp_path / "run"), algorithm, **options)
    run.train_until(1)
    snapshot = tmp_path / "run/checkpoints/episode_1.pt"
    monkeypatch.undo()
    monkeypatch.setattr("src.game.models.construction.load_backbone_config", lambda family: pytest.fail("read YAML"))
    monkeypatch.setattr("src.display.methods.PROJECT_ROOT", tmp_path)
    routes = tmp_path / "routes"
    routes.mkdir()
    config = dict(id="milestone", name="Milestone", algorithm=algorithm,
                  checkpoint="run/checkpoints/episode_1.pt", board_sizes=[BOARD_SIZE])
    if algorithm == "alphazero":
        config["max_simulations"] = 1
    (routes / "milestone.yaml").write_text(yaml.safe_dump(config))
    method = load_methods(routes)["milestone"]
    assert method.network == ("ResNet" if family == "resnet" else "Feedforward")
    assert 0 <= method.suggest([[0] * BOARD_SIZE for _ in range(BOARD_SIZE)], 1) < BOARD_SIZE ** 2
    model = method.agent.search.evaluator.evaluator if algorithm == "alphazero" else method.agent.model
    for name, value in run.learner.model.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    assert sum(evaluate(snapshot, games=2, seed=3).values()) == 2


@pytest.mark.parametrize("paths", [{}, {"run_dir": "run", "checkpoint": "file.pt"}])
def test_route_requires_one_checkpoint_source(paths):
    with pytest.raises(ValueError, match="exactly one"):
        RouteConfig(id="test", name="Test", algorithm="dqn", **paths)
