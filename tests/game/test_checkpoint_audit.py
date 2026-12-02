# builtin
from math import sqrt
import json

# external
import pytest
import torch

# internal
from scripts.audit_checkpoints import audit, json_safe, markdown, parameter_summary, probe, scan_state, summary
from src.game.constants import MODEL_IN_DIM
from src.game.models import build_model
from src.rl.models import Prediction


def test_scan_finds_nested_nonfinite_tensors_and_scalars():
    result = scan_state({"optimizer": {"momentum": torch.tensor([1.0, float("nan")])},
                         "replay": [float("inf"), torch.tensor([-2.0])], "counter": 3})
    assert result["floating_elements"] == 3
    assert result["nonfinite"] == [
        {"path": "state.optimizer.momentum", "count": 1},
        {"path": "state.replay[0]", "count": 1},
    ]
    assert result["max_abs"] == 2.0


def test_summary_keeps_finite_values_and_reports_historical_failures():
    stats = summary([1.0, float("nan"), 2.0, float("inf"), 10.0])
    assert stats["count"] == 5
    assert stats["nonfinite"] == 2
    assert stats["first_10pct_abs_mean"] == 1.0
    assert stats["last_10pct_abs_mean"] == 10.0
    assert summary([]) == {"count": 0, "nonfinite": 0}


def test_parameter_summary_uses_all_elements_for_global_rms():
    result = parameter_summary({"first": torch.tensor([3.0]), "second": torch.tensor([4.0, 0.0])})
    assert result["rms"] == pytest.approx(sqrt(25 / 3))
    assert result["max_abs"] == 4.0
    assert result["elements"] == 3


def test_corrupt_scalar_metadata_can_be_written_in_a_valid_json_report():
    value = {"metadata": {"lr": float("nan")}, "nested": [float("inf"), 1.0]}
    assert json.loads(json.dumps(json_safe(value), allow_nan=False)) == {
        "metadata": {"lr": "nan"}, "nested": ["inf", 1.0],
    }


def test_unreadable_checkpoint_remains_visible_in_report():
    result = {"run": "runs/broken", "path": "runs/broken/checkpoints/episode_1000.pt",
              "episodes": 1000, "error": "corrupt file", "issues": ["Audit failed"]}
    report = markdown([result])
    assert "1 checkpoints have numerical or integrity findings" in report
    assert "ERROR: corrupt file" in report


def test_probe_detects_overflow_even_with_finite_parameters():
    class OverflowModel(torch.nn.Module):
        def forward(self, observations):
            return Prediction(action_values=torch.full((len(observations), 169), float("inf")))

    result = probe(OverflowModel(), torch.zeros(2, MODEL_IN_DIM))
    assert result["nonfinite"] == ["action_values"]
    assert result["action_values"]["nonfinite"] == 338


@pytest.mark.parametrize("corrupt", [False, True])
@pytest.mark.parametrize("algorithm", ["dqn", "alphazero"])
def test_checkpoint_audit_checks_saved_state_history_and_model_loading(tmp_path, monkeypatch, corrupt, algorithm):
    model = build_model(algorithm, "feedforward")
    path = tmp_path / "dqn/feedforward/self_play/checkpoints/episode_1000.pt"
    path.parent.mkdir(parents=True)
    saved = {
        "metadata": {"algorithm": algorithm, "model_spec": model.spec, "opponent_mode": "self_play"},
        "learner": {"model": model.state_dict(), "optimizer": {"state": torch.tensor([float("nan") if corrupt else 0.1])},
                    "max_grad_norm": 1.0},
        "completed_episodes": 1000, "learner_updates": 2,
        "logs": {"data": {"loss": [(1, 1, 0, 0.1), (1000, 1, 1, float("inf") if corrupt else 0.05)],
                          "gradient_norm": [(1, 1, 0, 2.0), (1000, 1, 1, 0.5)]}},
    }
    if algorithm == "alphazero":
        saved["learner"]["updates"] = saved.pop("learner_updates")
        saved["counters"] = {"completed_episodes": saved.pop("completed_episodes")}
    torch.save(saved, path)
    monkeypatch.setattr("src.game.models.construction.load_backbone_config", lambda family: pytest.fail("read config"))
    result = audit(path, torch.zeros(2, MODEL_IN_DIM))
    assert bool(result["issues"]) is corrupt
    assert bool(result["state"]["nonfinite"]) is corrupt
    assert result["metrics"]["loss"]["nonfinite"] == int(corrupt)
    assert result["metrics"]["gradient_norm"]["fraction_above_clip"] == 0.5
    assert result["probe"]["nonfinite"] == []
    assert result["updates"] == 2
