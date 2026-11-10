from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts.train import load_config, main
from src.game.agent import GameAgent
from src.game.elements import GameAction
from src.rl.log import Logger
from src.rl.optimization import OneStepActorCritic, OneStepTDActionValue


@pytest.fixture(autouse=True)
def isolated_logger(monkeypatch):
    monkeypatch.setattr(Logger, '_instance', None)


def test_actor_critic_options_reach_optimizer():
    options = {'discount': 0.8, 'policy_step_size': 0.03, 'value_step_size': 0.04}
    agent = GameAgent(player_index=1, mode='policy', optimization_kwargs=options)
    method = agent.optimization_method
    assert isinstance(method, OneStepActorCritic)
    assert method.policy is agent.policy
    assert method.value_function is agent.value_function
    assert agent.q_function is None
    assert method.discount == 0.8
    assert method.policy_step_size == 0.03
    assert method.value_step_size == 0.04
    assert options == {'discount': 0.8, 'policy_step_size': 0.03, 'value_step_size': 0.04}


def test_action_value_options_reach_policy_and_optimizer():
    agent = GameAgent(
        player_index=2, mode='action_value',
        policy_kwargs={'epsilon': 0.6, 'epsilon_min': 0.2, 'epsilon_decay': 0.5},
        optimization_kwargs={'discount': 0.7, 'step_size': 0.08},
    )
    method = agent.optimization_method
    assert isinstance(method, OneStepTDActionValue)
    assert method.policy is agent.policy
    assert method.q_function is agent.q_function
    assert agent.value_function is None
    assert method.discount == 0.7
    assert method.step_size == 0.08
    assert agent.policy._epsilon == 0.6
    agent.policy.after_step()
    assert agent.policy._epsilon == 0.3
    agent.policy.after_step()
    assert agent.policy._epsilon == 0.2


@pytest.mark.parametrize('kwargs,error', [
    ({'mode': 'typo'}, ValueError),
    ({'policy_kwargs': {'typo': 1}}, TypeError),
    ({'optimization_kwargs': {'typo': 1}}, TypeError),
    ({'policy_kwargs': {'player_index': 2}}, TypeError),
    ({'optimization_kwargs': {'policy': None}}, TypeError),
    ({'q_function_kwargs': {'typo': 1}}, ValueError),
    ({'mode': 'action_value', 'value_function_kwargs': {'typo': 1}}, ValueError),
])
def test_invalid_agent_options_are_not_silently_ignored(kwargs, error):
    with pytest.raises(error):
        GameAgent(player_index=1, **kwargs)


@pytest.mark.parametrize('filename,optimizer', [
    ('one_step_actor_critic.yaml', OneStepActorCritic),
    ('one_step_td_action_value.yaml', OneStepTDActionValue),
])
def test_example_configs_construct_expected_agents(filename, optimizer):
    config_path = Path(__file__).resolve().parents[2] / 'configs' / 'train' / filename
    kwargs, episodes = load_config(config_path)
    kwargs.pop('save_path')
    assert episodes == 100
    agent = GameAgent(player_index=1, **kwargs)
    assert isinstance(agent.optimization_method, optimizer)


@pytest.mark.parametrize('config', [
    '', '[]', '42', '1: value',
    'save_path: runs/test\nmode: policy',
    'save_path: runs/test\nmode: policy\nnum_episodes: true',
    'save_path: runs/test\nmode: policy\nnum_episodes: 0',
    'save_path: runs/test\nmode: policy\nnum_episodes: 1.5',
    'save_path: runs/test\nmode: typo\nnum_episodes: 1',
    'save_path: 123\nmode: policy\nnum_episodes: 1',
    'save_path: runs/test\nmode: policy\nnum_episodes: 1\npolicy_kwargs: []',
    'save_path: runs/test\nmode: policy\nnum_episodes: 1\noptimization_kwargs: {1: 2}',
    'save_path: runs/test\nmode: policy\nnum_episodes: 1\nweights_path: []',
])
def test_invalid_config_rejected(tmp_path, config):
    path = tmp_path / 'invalid.yaml'
    path.write_text(config, encoding='utf-8')
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize('content', ['[unterminated', '!!python/object:builtins.object {}'])
def test_malformed_and_object_yaml_rejected(tmp_path, content):
    path = tmp_path / 'invalid.yaml'
    path.write_text(content, encoding='utf-8')
    with pytest.raises(yaml.YAMLError):
        load_config(path)


def test_cli_reports_missing_file(capsys, tmp_path):
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path / 'missing.yaml')])
    assert error.value.code == 2
    assert 'error:' in capsys.readouterr().err


def test_cli_reports_unknown_constructor_option(capsys, tmp_path):
    path = tmp_path / 'invalid.yaml'
    path.write_text(yaml.safe_dump({
        'save_path': str(tmp_path / 'run'), 'mode': 'policy', 'num_episodes': 1,
        'optimization_kwargs': {'typo': 1},
    }), encoding='utf-8')
    with pytest.raises(SystemExit) as error:
        main([str(path)])
    assert error.value.code == 2
    assert 'typo' in capsys.readouterr().err


@pytest.mark.parametrize('mode,filename', [('policy', 'policy_weights.npy'), ('action_value', 'q_weights.npy')])
def test_yaml_cli_trains_and_saves_one_episode(tmp_path, monkeypatch, mode, filename):
    moves = iter([(0, 0), (2, 0), (2, 1), (0, 1), (0, 2), (2, 2),
                  (4, 0), (0, 3), (0, 4), (4, 1), (4, 2), (0, 5)])
    # Choose a legal, deterministic short episode while running real optimizer updates.
    monkeypatch.setattr(GameAgent, 'decide_train',
                        lambda self, state: GameAction(state.get_player_index(), next(moves)))
    output = tmp_path / 'run'
    path = tmp_path / 'training.yaml'
    path.write_text(yaml.safe_dump({
        'save_path': str(output), 'mode': mode, 'num_episodes': 1,
        'optimization_kwargs': {'discount': 0.85},
    }), encoding='utf-8')

    main([str(path)])

    checkpoint = output / 'parameters'
    assert (checkpoint / filename).is_file()
    assert (output / 'logs' / 'episode_length.csv').is_file()
    assert list((output / 'logs').glob('*.png'))
    loaded = GameAgent(player_index=1, weights_path=str(checkpoint), mode=mode)
    model = loaded.policy if mode == 'policy' else loaded.q_function
    np.testing.assert_array_equal(model._weights, np.load(checkpoint / filename))
