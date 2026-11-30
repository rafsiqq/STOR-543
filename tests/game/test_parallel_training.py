# builtin
from pathlib import Path

# external
import pytest
import torch
import yaml

# internal
from scripts.train_parallel import main, training_runs
from scripts import train_parallel


def base_config(tmp_path, **overrides):
    config = dict(algorithm="sarsa", model="feedforward", opponent="tactical",
                  opponent_kwargs={"mistake_rate": 0.5}, num_episodes=1,
                  checkpoint_episodes=[1], save_path=str(tmp_path / "sarsa/feedforward/tactical"),
                  seed=1, plot_metrics=False, learner_kwargs={"max_grad_norm": 1.0},
                  optimizer={"name": "sgd", "learning_rate": 0.01})
    config.update(overrides)
    path = tmp_path / "base.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_matrix_preserves_method_settings_and_separates_outputs(tmp_path):
    path = base_config(tmp_path)
    runs = training_runs([path])
    assert len(runs) == 4
    assert {(run["model"], run["opponent"]) for run in runs} == {
        (family, opponent) for family in ("feedforward", "resnet")
        for opponent in ("self_play", "tactical")
    }
    for run in runs:
        assert Path(run["save_path"]) == tmp_path / "sarsa" / run["model"] / run["opponent"]
        assert run["optimizer"] == {"name": "sgd", "learning_rate": 0.01}
        assert run["seed"] == 1
        assert run["checkpoint_episodes"] == [1]
        assert run.get("opponent_kwargs", {}) == ({"mistake_rate": 0.5} if run["opponent"] == "tactical" else {})
    assert not (tmp_path / "sarsa").exists()
    with pytest.raises(ValueError, match="Duplicate"):
        training_runs([path, path])


def test_matrix_tactical_runs_record_default_schedule(tmp_path):
    path = base_config(tmp_path, opponent="self_play", opponent_kwargs={})
    config = yaml.safe_load(path.read_text())
    config.pop("opponent_kwargs")
    path.write_text(yaml.safe_dump(config))
    for run in training_runs([path]):
        assert run.get("opponent_kwargs") == (
            dict(mistake_rate=0.8, mistake_rate_final=0.0, mistake_rate_episodes=2500)
            if run["opponent"] == "tactical" else None
        )


def test_preflight_protects_checkpoints_and_requires_complete_resume_matrix(tmp_path):
    path = base_config(tmp_path)
    runs = training_runs([path])
    with pytest.raises(ValueError, match="Cannot resume"):
        training_runs([path], resume=True)
    for run in runs:
        output = Path(run["save_path"])
        output.mkdir(parents=True)
        (output / "checkpoint.pt").touch()
    with pytest.raises(ValueError, match="Checkpoint exists"):
        training_runs([path])
    assert all(run["resume"] for run in training_runs([path], resume=True))


@pytest.mark.parametrize("option", ["initial_model", "model_kwargs"])
def test_backbone_specific_overrides_are_rejected(tmp_path, option):
    path = base_config(tmp_path, **{option: "weights.pt" if option == "initial_model" else {"channels": 4}})
    with pytest.raises(ValueError, match="comparisons"):
        training_runs([path])


def test_dry_run_prints_four_configs_without_creating_runs(tmp_path, capsys):
    path = base_config(tmp_path)
    assert main([str(path), "--dry-run"]) == 0
    configs = list(yaml.safe_load_all(capsys.readouterr().out))
    assert len([config for config in configs if config]) == 4
    assert not (tmp_path / "sarsa").exists()


@pytest.mark.parametrize("option", ["--jobs", "--threads"])
def test_invalid_parallelism_rejected(tmp_path, option):
    with pytest.raises(SystemExit) as error:
        main([str(base_config(tmp_path)), option, "0"])
    assert error.value.code == 2


def test_launcher_trains_all_four_runs_and_resumes(tmp_path):
    config = yaml.safe_load((train_parallel.ROOT / "configs/train/one_step_td_action_value.yaml").read_text())
    config.update(num_episodes=1, checkpoint_episodes=[1], plot_metrics=False,
                  save_path=str(tmp_path / "sarsa/feedforward/self_play"))
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump(config))
    result = main([str(path), "--jobs", "2"])
    assert result == 0, "\n".join(log.read_text() for log in tmp_path.rglob("train.log"))
    for config in training_runs([path], resume=True):
        output = Path(config["save_path"])
        saved = torch.load(output / "checkpoint.pt", weights_only=True)
        assert saved["completed_episodes"] == 1
        assert saved["metadata"]["model_spec"]["family"] == config["model"]
        assert saved["metadata"]["opponent_mode"] == config["opponent"]
        assert (output / "checkpoints/episode_1.pt").is_file()
        assert (output / "training.yaml").is_file()
        assert "games=1" in (output / "train.log").read_text()
    assert main([str(path), "--jobs", "2", "--resume"]) == 0


def test_child_failure_is_reported_and_concurrency_is_bounded(tmp_path, monkeypatch):
    running = set()
    started = []

    class Process:
        def __init__(self, command, **kwargs):
            self.checks = 0
            self.code = int(not started)
            started.append(command)
            running.add(self)
            assert len(running) <= 2
            assert kwargs["env"]["OMP_NUM_THREADS"] == "3"

        def poll(self):
            self.checks += 1
            if self.checks < 2:
                return None
            running.discard(self)
            return self.code

    monkeypatch.setattr(train_parallel.subprocess, "Popen", Process)
    monkeypatch.setattr(train_parallel, "sleep", lambda seconds: None)
    assert main([str(base_config(tmp_path)), "--jobs", "2", "--threads", "3"]) == 1
    assert len(started) == 4
    assert not running


def test_interrupt_terminates_running_children(tmp_path, monkeypatch):
    processes = []

    class Process:
        def __init__(self, *args, **kwargs):
            self.code = None
            processes.append(self)

        def poll(self):
            return self.code

        def terminate(self):
            self.code = -15

        def wait(self, timeout):
            assert self.code == -15

    def interrupt(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(train_parallel.subprocess, "Popen", Process)
    monkeypatch.setattr(train_parallel, "sleep", interrupt)
    assert main([str(base_config(tmp_path))]) == 130
    assert len(processes) == 4
    assert all(process.code == -15 for process in processes)
