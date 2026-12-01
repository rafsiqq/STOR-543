# builtin
from pathlib import Path

# external
import pytest
import torch
import yaml

# internal
from scripts.train import load_config, main
from src.game.train import GameSelfPlayTrainer


def trainer(path, **overrides):
    options = {
        "model": "feedforward",
        "seed": 543,
        "search_kwargs": {"max_simulations": 2},
        "replay_kwargs": {"capacity": 512, "min_size": 4},
        "batch_size": 4,
        "updates_per_round": 2,
        "plot_metrics": False,
    } | overrides
    return GameSelfPlayTrainer(path, **options)


def test_round_collects_games_before_any_updates_and_refreshes_next_round(tmp_path, monkeypatch):
    run = trainer(tmp_path, games_per_round=2)
    model = run.learner.model
    before = {name: value.clone() for name, value in model.state_dict().items()}
    collect = run.collector.collect_trajectory
    collection_weights = []

    def checked_collection(*args, **kwargs):
        collection_weights.append({name: value.clone() for name, value in model.state_dict().items()})
        assert run.learner_updates == 0
        return collect(*args, **kwargs)

    monkeypatch.setattr(run.collector, 'collect_trajectory', checked_collection)
    metrics = run.run_train_round()
    assert len(collection_weights) == 2
    for snapshot in collection_weights:
        for name, value in snapshot.items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert run.collector.agent.search.evaluator.evaluator is model
    assert run.completed_rounds == 1
    assert run.completed_episodes == 2
    assert run.environment_steps == run.generated_positions == len(run.replay)
    assert run.learner_updates == metrics['updates'] == 2
    assert run.sampled_positions == 8
    assert metrics['samples_per_new_position'] == pytest.approx(8 / run.generated_positions)
    assert any(not torch.equal(value, before[name]) for name, value in model.state_dict().items())
    monkeypatch.setattr(run.collector, 'collect_trajectory', collect)
    run.run_train_round()
    assert run.completed_episodes == 4
    assert run.learner_updates == 4


def test_replay_warmup_skips_updates_without_changing_weights(tmp_path):
    run = trainer(tmp_path, replay_kwargs={'capacity': 1000, 'min_size': 1000})
    before = {name: value.clone() for name, value in run.learner.model.state_dict().items()}
    metrics = run.run_train_round()
    assert 0 < len(run.replay) < 1000
    assert metrics['updates'] == run.learner_updates == run.sampled_positions == 0
    for name, value in run.learner.model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("family", ["cnn", "feedforward"])
def test_checkpoint_resume_matches_uninterrupted_training(tmp_path, family):
    continuous = trainer(tmp_path / 'continuous', model=family)
    continuous.run_train_round()
    expected_metrics = continuous.run_train_round()
    split = trainer(tmp_path / 'split', model=family)
    split.run_train_round()
    split.save_results()
    restored = trainer(tmp_path / 'split', model=family, resume=True)
    assert restored.run_train_round() == expected_metrics
    for name in ('completed_rounds', 'completed_episodes', 'environment_steps', 'generated_positions', 'sampled_positions', 'learner_updates'):
        assert getattr(restored, name) == getattr(continuous, name)
    for name, tensor in restored.learner.model.state_dict().items():
        torch.testing.assert_close(tensor, continuous.learner.model.state_dict()[name], rtol=0, atol=0)
    assert restored.logger.state_dict() == continuous.logger.state_dict()
    actual, expected = restored.replay.sample(4), continuous.replay.sample(4)
    for left, right in zip(actual, expected):
        assert left.state.get_state_key() == right.state.get_state_key()
        assert left.policy_target == right.policy_target
        assert left.outcome == right.outcome
    assert (tmp_path / 'split' / 'logs' / 'train_loss.csv').is_file()


def test_cli_resumes_to_cumulative_episode_budget(tmp_path):
    output = tmp_path / 'run'
    path = tmp_path / 'training.yaml'
    config = {
        'algorithm': 'alphazero', 'model': 'feedforward', 'save_path': str(output), 'num_episodes': 1,
        'seed': 543, 'batch_size': 4, 'updates_per_round': 2,
        'search_kwargs': {'max_simulations': 1},
        'replay_kwargs': {'capacity': 512, 'min_size': 4},
        'checkpoint_interval': 1,
    }
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    main([str(path)])
    checkpoint = torch.load(output / 'checkpoint.pt', weights_only=True)
    assert checkpoint['metadata']['algorithm'] == 'alphazero'
    assert checkpoint['counters']['completed_rounds'] == 1
    assert checkpoint['learner']['updates'] == 2
    config['resume'] = True
    config['num_episodes'] = 2
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    main([str(path)])
    checkpoint = torch.load(output / 'checkpoint.pt', weights_only=True)
    assert checkpoint['counters']['completed_rounds'] == 2
    assert checkpoint['counters']['completed_episodes'] == 2
    assert checkpoint['learner']['updates'] == 4


def test_example_config_constructs_self_play_components(tmp_path):
    path = Path(__file__).resolve().parents[2] / 'configs' / 'train' / 'alphazero.yaml'
    options, count = load_config(path)
    options['save_path'] = str(tmp_path)
    run = GameSelfPlayTrainer(**options)
    assert count > 0
    assert run.games_per_round == 4
    assert run.replay.min_size == 512


@pytest.mark.parametrize('options', [
    {'games_per_round': 0}, {'updates_per_round': True}, {'batch_size': 0},
    {'checkpoint_interval': 0}, {'reference_player': 3}, {'seed': True},
    {'search_kwargs': {'max_simulations': 0}},
    {'batch_size': 513}, {'resume': 1},
])
def test_invalid_settings_are_rejected(tmp_path, options):
    with pytest.raises(ValueError):
        trainer(tmp_path, **options)


def test_existing_checkpoint_and_mismatched_resume_are_rejected(tmp_path):
    run = trainer(tmp_path)
    run.save_results()
    with pytest.raises(ValueError, match='enable resume'):
        trainer(tmp_path)
    with pytest.raises(ValueError, match='configuration'):
        trainer(tmp_path, resume=True, games_per_round=2)


def test_checkpoints_are_not_saved_during_or_after_a_failed_round(tmp_path, monkeypatch):
    run = trainer(tmp_path)

    def interrupted(*args, **kwargs):
        with pytest.raises(RuntimeError, match='between completed rounds'):
            run.save_results()
        raise RuntimeError('interrupted collection')

    monkeypatch.setattr(run.collector, 'collect_trajectory', interrupted)
    with pytest.raises(RuntimeError, match='interrupted collection'):
        run.run_train_round()
    with pytest.raises(RuntimeError, match='between completed rounds'):
        run.save_results()
    assert not run.checkpoint_path.exists()


@pytest.mark.parametrize('change', [
    {'num_rounds': 0}, {'search_kwargs': []}, {'replay_kwargs': {'typo': 1}},
    {'num_rounds': 1}, {'strategy_kwargs': {}},
])
def test_invalid_self_play_configs_fail_explicitly(tmp_path, change):
    path = tmp_path / 'invalid.yaml'
    path.write_text(yaml.safe_dump({
        'save_path': str(tmp_path / 'run'), 'algorithm': 'alphazero', 'model': 'feedforward', 'num_episodes': 1,
    } | change), encoding='utf-8')
    with pytest.raises((ValueError, TypeError)):
        options, _ = load_config(path)
        GameSelfPlayTrainer(**options)
