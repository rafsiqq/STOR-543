# builtin
from concurrent.futures import ThreadPoolExecutor

# external
import torch
import pytest
import yaml
from fastapi.testclient import TestClient

# internal
from src.display.methods import PROJECT_ROOT, load_methods
from src.display.server import create_app
from src.game.constants import BOARD_SIZE
from src.game.train import GameTrainer
from src.rl.experience import Decision


@pytest.fixture
def configured_routes(tmp_path):
    directory = tmp_path / 'routes'
    directory.mkdir()
    for id, algorithm in [
        ('actor', 'actor_critic'), ('td', 'sarsa'),
        ('sarsa_lambda', 'sarsa_lambda'), ('dqn', 'dqn'), ('ppo', 'ppo'),
    ]:
        run_dir = tmp_path / id
        trainer = GameTrainer(str(run_dir), algorithm, plot_metrics=False)
        with torch.no_grad():
            for parameter in trainer.learner.model.parameters():
                parameter.zero_()
        trainer.save_results()
        (directory / f'{id}.yaml').write_text(yaml.safe_dump({
            'id': id, 'name': id.title(), 'run_dir': str(run_dir), 'algorithm': algorithm,
            'board_sizes': [BOARD_SIZE],
        }), encoding='utf-8')
    return directory


def position(player=1):
    board = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    if player == -1:
        board[0][0] = 1
    return {'board': board, 'current_player': player, 'stones_left': 1 if player == 1 else 2}


def test_method_catalog_exposes_metadata_not_paths(configured_routes):
    with TestClient(create_app(configured_routes)) as client:
        response = client.get('/api/methods')
        assert response.status_code == 200
        methods = {method['id']: method for method in response.json()}
        assert set(methods) == {'human', 'random', 'actor', 'td', 'sarsa_lambda', 'dqn', 'ppo'}
        assert methods['actor'] == {
            'id': 'actor', 'name': 'Actor', 'input': 'computer',
            'route': '/api/move/actor', 'board_sizes': [BOARD_SIZE],
        }
        assert methods['random']['board_sizes'] == list(range(1, 20))


@pytest.mark.parametrize('id', ['actor', 'td', 'sarsa_lambda', 'dqn', 'ppo'])
@pytest.mark.parametrize('player', [1, -1])
def test_models_suggest_empty_cells_for_both_players(configured_routes, id, player):
    payload = position(player)
    payload['board'][3][4] = -1
    if player == 1:
        payload['board'][1][1] = 1
        payload['board'][1][2] = -1
    with TestClient(create_app(configured_routes)) as client:
        response = client.post(f'/api/move/{id}', json=payload)
        assert response.status_code == 200, response.text
        action = response.json()['action']
        assert type(action) is int and 0 <= action < BOARD_SIZE ** 2
        assert payload['board'][action // BOARD_SIZE][action % BOARD_SIZE] == 0


def test_browser_white_is_converted_without_mutating_player_state(configured_routes, monkeypatch):
    app = create_app(configured_routes)
    with TestClient(app) as client:
        method = app.state.methods['td']
        captured = []
        def suggest(state, **kwargs):
            captured.append(state.board.copy())
            return Decision(state.get_valid_actions()[0])
        monkeypatch.setattr(method.agent, 'act', suggest)
        payload = position(-1)
        payload['board'][2][3] = -1
        assert client.post('/api/move/td', json=payload).status_code == 200
        assert captured[0][0, 0] == 1
        assert captured[0][2, 3] == 2
        assert -1 not in captured[0]
        assert method.agent.model.training is False


def test_concurrent_requests_do_not_mutate_players_or_weights(configured_routes):
    app = create_app(configured_routes)
    with TestClient(app) as client:
        method = app.state.methods['td']
        weights = {name: value.clone() for name, value in method.agent.model.state_dict().items()}
        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(
                lambda player: client.post('/api/move/td', json=position(player)), [1, -1] * 4
            ))
        assert all(response.status_code == 200 for response in responses)
        for name, value in method.agent.model.state_dict().items():
            assert torch.equal(value, weights[name])



@pytest.mark.parametrize('id', ['actor', 'td', 'sarsa_lambda', 'dqn', 'ppo'])
def test_trained_models_reject_smaller_boards(configured_routes, id):
    with TestClient(create_app(configured_routes)) as client:
        response = client.post(f'/api/move/{id}', json={
            'board': [[0] * 9 for _ in range(9)], 'current_player': 1, 'stones_left': 1,
        })
        assert response.status_code == 422
        assert str(BOARD_SIZE) in response.json()['detail']


@pytest.mark.parametrize('id', ['actor', 'td', 'sarsa_lambda', 'dqn', 'ppo'])
@pytest.mark.parametrize('ended', ['win', 'full'])
def test_finished_positions_have_no_suggestion(configured_routes, id, ended):
    payload = position()
    if ended == 'win':
        payload['board'][0][:6] = [1] * 6
    else:
        payload['board'] = [[1] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    with TestClient(create_app(configured_routes)) as client:
        response = client.post(f'/api/move/{id}', json=payload)
        assert response.status_code == 200
        assert response.json() == {'action': None}


@pytest.mark.parametrize('failure', ['missing', 'shape', 'nan', 'corrupt'])
def test_checkpoint_errors_skip_the_route_and_report_config_path(configured_routes, failure, capsys):
    path = configured_routes.parent / 'td' / 'checkpoint.pt'
    if failure == 'missing':
        path.unlink()
    elif failure == 'shape':
        checkpoint = torch.load(path, weights_only=True)
        checkpoint['learner']['model']['q_head.weight'] = torch.zeros(1, 1)
        torch.save(checkpoint, path)
    elif failure == 'nan':
        checkpoint = torch.load(path, weights_only=True)
        checkpoint['learner']['model']['q_head.weight'].fill_(float('nan'))
        torch.save(checkpoint, path)
    else:
        path.write_bytes(b'not a Torch checkpoint')
    with TestClient(create_app(configured_routes)) as client:
        methods = {method['id'] for method in client.get('/api/methods').json()}
        assert 'td' not in methods
        assert {'actor', 'sarsa_lambda', 'dqn'} <= methods
        assert client.post('/api/move/td', json=position()).status_code == 404
    assert 'td.yaml' in capsys.readouterr().out


@pytest.mark.parametrize('change', [
    {'id': 'random'}, {'id': 'human'}, {'id': 'bad/path'}, {'algorithm': 'typo'},
    {'board_sizes': [9]}, {'unknown': True},
])
def test_invalid_route_configs_are_skipped(configured_routes, change, capsys):
    path = configured_routes / 'td.yaml'
    config = yaml.safe_load(path.read_text())
    config.update(change)
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    assert 'td' not in load_methods(configured_routes)
    assert 'td.yaml' in capsys.readouterr().out


def test_duplicate_method_ids_are_skipped_and_reported(configured_routes, capsys):
    (configured_routes / 'duplicate.yml').write_text((configured_routes / 'td.yaml').read_text())
    assert set(load_methods(configured_routes)) == {'actor', 'td', 'sarsa_lambda', 'dqn', 'ppo'}
    assert 'Duplicate' in capsys.readouterr().out


def test_repository_configs_resolve_relative_run_dirs(monkeypatch, tmp_path):
    # Use the user's actual trained checkpoints, independent of the working directory.
    config_dir = PROJECT_ROOT / 'configs' / 'routes'
    configs = [yaml.safe_load(path.read_text()) for path in config_dir.glob('*.yaml')]
    if any(not (PROJECT_ROOT / config['run_dir'] / 'checkpoint.pt').is_file() for config in configs):
        pytest.skip('Local training runs are not present')
    monkeypatch.chdir(tmp_path)
    methods = load_methods(config_dir)
    assert set(methods) == {config['id'] for config in configs}
    for method in methods.values():
        for player in (1, -1):
            payload = position(player)
            action = method.suggest(payload['board'], player)
            assert payload['board'][action // BOARD_SIZE][action % BOARD_SIZE] == 0


@pytest.mark.parametrize('player', [1, -1])
def test_sarsa_lambda_route_uses_greedy_learned_q_values(configured_routes, player):
    path = configured_routes.parent / 'sarsa_lambda' / 'checkpoint.pt'
    checkpoint = torch.load(path, weights_only=True)
    checkpoint['learner']['model']['q_head.bias'][0] = 100
    checkpoint['learner']['model']['q_head.bias'][8] = 10
    torch.save(checkpoint, path)
    payload = position(player)
    payload['board'][0][0] = 1
    if player == 1:
        payload['board'][0][1:3] = [-1, -1]
    with TestClient(create_app(configured_routes)) as client:
        for _ in range(3):
            response = client.post('/api/move/sarsa_lambda', json=payload)
            assert response.status_code == 200, response.text
            assert response.json() == {'action': 8}


def test_sarsa_lambda_route_skips_a_value_only_td_checkpoint(configured_routes, capsys):
    run = configured_routes.parent / 'value_only'
    trainer = GameTrainer(str(run), 'td_lambda', plot_metrics=False)
    trainer.save_results()
    path = configured_routes / 'sarsa_lambda.yaml'
    config = yaml.safe_load(path.read_text())
    config['run_dir'] = str(run)
    path.write_text(yaml.safe_dump(config))
    assert 'sarsa_lambda' not in load_methods(configured_routes)
    assert 'sarsa_lambda.yaml' in capsys.readouterr().out


def test_dqn_route_returns_greedy_legal_move(configured_routes):
    path = configured_routes.parent / 'dqn' / 'checkpoint.pt'
    checkpoint = torch.load(path, weights_only=True)
    checkpoint['learner']['model']['output.bias'][0] = 100
    torch.save(checkpoint, path)
    payload = position()
    payload['board'][0][0] = 1
    payload['board'][1][1] = 1
    payload['board'][1][2] = -1
    with TestClient(create_app(configured_routes)) as client:
        response = client.post('/api/move/dqn', json=payload)
        assert response.status_code == 200, response.text
        assert response.json() == {'action': 1}
