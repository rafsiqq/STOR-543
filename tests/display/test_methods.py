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
from src.game.train import GameSelfPlayTrainer, GameTrainer
from src.rl.experience import Decision


@pytest.mark.parametrize("family", ["cnn", "feedforward", "resnet"])
@pytest.mark.parametrize("algorithm", ["dqn", "sarsa", "sarsa_lambda", "actor_critic", "alphazero", "ppo", "klent"])
def test_routes_reconstruct_saved_architecture_without_current_yaml(tmp_path, monkeypatch, family, algorithm):
    run_dir = tmp_path / "run"
    trainer_type = GameSelfPlayTrainer if algorithm == "alphazero" else GameTrainer
    trainer = trainer_type(str(run_dir), algorithm, model=family, plot_metrics=False)
    trainer.save_results()
    directory = tmp_path / "routes"
    directory.mkdir()
    config = {
        "id": "saved", "name": "Saved model", "algorithm": algorithm,
        "run_dir": str(run_dir), "board_sizes": [BOARD_SIZE],
    }
    if algorithm == "alphazero":
        config["max_simulations"] = 1
    (directory / "saved.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.setattr("src.game.models.construction.load_backbone_config", lambda family: pytest.fail("read YAML"))
    method = load_methods(directory)["saved"]
    payload = position()
    action = method.suggest(payload["board"], payload["current_player"])
    assert 0 <= action < BOARD_SIZE ** 2
    action = method.suggest(payload["board"], payload["current_player"], mode="collect")
    assert 0 <= action < BOARD_SIZE ** 2


@pytest.fixture
def configured_routes(tmp_path):
    directory = tmp_path / 'routes'
    directory.mkdir()
    for id, algorithm in [
        ('actor', 'actor_critic'), ('td', 'sarsa'),
        ('sarsa_lambda', 'sarsa_lambda'), ('dqn', 'dqn'), ('ppo', 'ppo'),
    ]:
        run_dir = tmp_path / id
        trainer = GameTrainer(str(run_dir), algorithm, model="feedforward", plot_metrics=False)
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


@pytest.mark.parametrize('algorithm', ['sarsa', 'sarsa_lambda', 'dqn', 'actor_critic', 'ppo', 'klent'])
def test_sample_route_uses_checkpoint_policy(tmp_path, monkeypatch, algorithm):
    run_dir = tmp_path / 'run'
    options = {'alpha': 0.7, 'beta': 0.2} if algorithm == 'klent' else {}
    trainer = GameTrainer(
        str(run_dir), algorithm, model='feedforward', strategy_kwargs=options, plot_metrics=False,
    )
    value_policy = algorithm in ('sarsa', 'sarsa_lambda', 'dqn')
    if value_policy:
        trainer.collector.agent.strategy.epsilon = 0.23
    with torch.no_grad():
        for parameter in trainer.learner.model.parameters():
            parameter.zero_()
        for role, bias in [('policy', 1.0), ('action_value', 2.0)]:
            if role in trainer.learner.model.models:
                trainer.learner.model.models[role].head.bias[0] = 100
                trainer.learner.model.models[role].head.bias[8] = bias
    trainer.save_results()
    routes = tmp_path / 'routes'
    routes.mkdir()
    (routes / 'saved.yaml').write_text(yaml.safe_dump({
        'id': 'saved', 'name': 'Saved', 'algorithm': algorithm, 'run_dir': str(run_dir),
    }))
    sampled = []

    def sample(weights, count, **kwargs):
        sampled.append(weights.clone())
        return torch.tensor([9])

    monkeypatch.setattr(torch, 'multinomial', sample)
    payload = position(-1)
    with TestClient(create_app(routes)) as client:
        for mode in (None, 'evaluate'):
            body = payload if mode is None else payload | {'mode': mode}
            assert client.post('/api/move/saved', json=body).json() == {'action': 8}
        assert not sampled
        response = client.post('/api/move/saved', json=payload | {'mode': 'collect'})
        assert response.status_code == 200, response.text
        assert response.json() == {'action': 9}
        assert client.post('/api/move/saved', json=payload | {'mode': 'invalid'}).status_code == 422
    assert len(sampled) == 1
    weights = sampled[0]
    if value_policy:
        expected = torch.full_like(weights, 0.23 / (BOARD_SIZE ** 2 - 1))
        expected[0] = 0
        expected[8] += 0.77
    else:
        logits = torch.zeros_like(weights)
        logits[0] = -torch.inf
        logits[8] = (2.0 + 0.2) / 0.9 if algorithm == 'klent' else 1.0
        expected = logits.softmax(dim=-1)
    torch.testing.assert_close(weights, expected)


def test_sample_search_route_uses_visit_distribution(configured_search_route, monkeypatch):
    with TestClient(create_app(configured_search_route)) as client:
        search = client.app.state.methods['alphazero'].agent.search
        original_search = search.search
        distributions = []

        def search_position(state):
            result = original_search(state)
            distributions.append(result.get_action_probabilities())
            return result

        def sample(weights, count, **kwargs):
            expected = torch.tensor(list(distributions[-1].values()), dtype=weights.dtype)
            torch.testing.assert_close(weights, expected)
            index = int(torch.nonzero(weights > 0)[-1].item())
            return torch.tensor([index])

        monkeypatch.setattr(search, 'search', search_position)
        monkeypatch.setattr(torch, 'multinomial', sample)
        response = client.post('/api/move/alphazero', json=position() | {'mode': 'collect'})
        assert response.status_code == 200, response.text
        assert len(distributions) == 1
        actions = list(distributions[0])
        expected = [action for action in actions if distributions[0][action] > 0][-1]
        assert response.json() == {'action': expected.flattened_index()}


def test_method_catalog_exposes_metadata_not_paths(configured_routes):
    with TestClient(create_app(configured_routes)) as client:
        response = client.get('/api/methods')
        assert response.status_code == 200
        methods = {method['id']: method for method in response.json()}
        assert set(methods) == {'human', 'random', 'tactical', 'actor', 'td', 'sarsa_lambda', 'dqn', 'ppo'}
        assert methods['actor'] == {
            'id': 'actor', 'name': 'Actor', 'input': 'computer',
            'route': '/api/move/actor', 'board_sizes': [BOARD_SIZE],
            'method': 'Actor Critic', 'network': 'Feedforward',
        }
        assert methods['dqn']['network'] == 'Feedforward'
        assert methods['human']['method'] == 'Human' and methods['human']['network'] is None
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
        checkpoint['learner']['model']['models.action_value.head.weight'] = torch.zeros(1, 1)
        torch.save(checkpoint, path)
    elif failure == 'nan':
        checkpoint = torch.load(path, weights_only=True)
        checkpoint['learner']['model']['models.action_value.head.weight'].fill_(float('nan'))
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
    config_dir = PROJECT_ROOT / 'configs' / 'routes'
    configs = [yaml.safe_load(path.read_text()) for path in config_dir.glob('*.yaml')]
    assert configs
    for config in configs:
        run_dir = tmp_path / config['run_dir']
        assert run_dir.is_relative_to(tmp_path)
        trainer_type = GameSelfPlayTrainer if config['algorithm'] == 'alphazero' else GameTrainer
        trainer = trainer_type(str(run_dir), config['algorithm'], model="feedforward", plot_metrics=False)
        trainer.save_results()
    monkeypatch.setattr('src.display.methods.PROJECT_ROOT', tmp_path)
    working_dir = tmp_path / 'elsewhere'
    working_dir.mkdir()
    monkeypatch.chdir(working_dir)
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
    checkpoint['learner']['model']['models.action_value.head.bias'][0] = 100
    checkpoint['learner']['model']['models.action_value.head.bias'][8] = 10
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
    trainer = GameTrainer(str(run), 'td_lambda', model="feedforward", plot_metrics=False)
    trainer.save_results()
    path = configured_routes / 'sarsa_lambda.yaml'
    config = yaml.safe_load(path.read_text())
    config['run_dir'] = str(run)
    path.write_text(yaml.safe_dump(config))
    assert 'sarsa_lambda' not in load_methods(configured_routes)
    assert 'sarsa_lambda.yaml' in capsys.readouterr().out


@pytest.fixture
def configured_search_route(tmp_path):
    run_dir = tmp_path / 'run'
    trainer = GameSelfPlayTrainer(
        str(run_dir), model="feedforward", seed=543, batch_size=4,
        search_kwargs={'max_simulations': 1}, replay_kwargs={'capacity': 8},
    )
    with torch.no_grad():
        for parameter in trainer.learner.model.parameters():
            parameter.zero_()
        trainer.learner.model.models["policy"].head.bias[0] = 100
        trainer.learner.model.models["policy"].head.bias[8] = 10
    trainer.save_results()
    directory = tmp_path / 'routes'
    directory.mkdir()
    (directory / 'alphazero.yaml').write_text(yaml.safe_dump({
        'id': 'alphazero', 'name': 'AlphaZero MCTS', 'algorithm': 'alphazero',
        'run_dir': str(run_dir), 'board_sizes': [BOARD_SIZE], 'max_simulations': 2,
    }), encoding='utf-8')
    return directory


@pytest.mark.parametrize('player', [1, -1])
def test_search_route_uses_legal_deterministic_mcts_for_both_players(configured_search_route, player):
    app = create_app(configured_search_route)
    payload = position(player)
    payload['board'][0][0] = 1
    if player == 1:
        payload['board'][0][1:3] = [-1, -1]
    with TestClient(app) as client:
        method = app.state.methods['alphazero']
        model = method.agent.search.evaluator.evaluator
        weights = {name: value.clone() for name, value in model.state_dict().items()}
        assert method.agent.search.config.max_simulations == 2
        catalog = client.get('/api/methods').json()
        assert any(item['id'] == 'alphazero' for item in catalog)
        for _ in range(2):
            response = client.post('/api/move/alphazero', json=payload)
            assert response.status_code == 200, response.text
            assert response.json() == {'action': 8}
        payload['board'][0][:6] = [1] * 6
        assert client.post('/api/move/alphazero', json=payload).json() == {'action': None}
        assert client.post('/api/move/alphazero', json={
            'board': [[0] * 9 for _ in range(9)], 'current_player': 1, 'stones_left': 1,
        }).status_code == 422
    assert not model.training
    assert all(parameter.grad is None for parameter in model.parameters())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, weights[name], rtol=0, atol=0)


def test_search_route_defaults_to_checkpoint_search_budget(configured_search_route):
    path = configured_search_route / 'alphazero.yaml'
    config = yaml.safe_load(path.read_text())
    del config['max_simulations']
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    method = load_methods(configured_search_route)['alphazero']
    assert method.agent.search.config.max_simulations == 1


@pytest.mark.parametrize('change', [
    {'win_count': 5}, {'reference_player': 3}, {'algorithm': 'actor_critic'},
    {'model_spec': {}}, {'search': {'max_simulations': 0}},
])
def test_search_routes_reject_incompatible_metadata(configured_search_route, change, capsys):
    config_path = configured_search_route / 'alphazero.yaml'
    config = yaml.safe_load(config_path.read_text())
    del config['max_simulations']
    config_path.write_text(yaml.safe_dump(config), encoding='utf-8')
    path = configured_search_route.parent / 'run' / 'checkpoint.pt'
    checkpoint = torch.load(path, weights_only=True)
    checkpoint['metadata'].update(change)
    torch.save(checkpoint, path)
    assert 'alphazero' not in load_methods(configured_search_route)
    assert 'alphazero.yaml' in capsys.readouterr().out


@pytest.mark.parametrize('simulations', [0, -1, True, 1.5])
def test_search_routes_reject_invalid_simulation_budgets(configured_search_route, simulations, capsys):
    path = configured_search_route / 'alphazero.yaml'
    config = yaml.safe_load(path.read_text())
    config['max_simulations'] = simulations
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    assert 'alphazero' not in load_methods(configured_search_route)
    assert 'alphazero.yaml' in capsys.readouterr().out


def test_dqn_route_returns_greedy_legal_move(configured_routes):
    path = configured_routes.parent / 'dqn' / 'checkpoint.pt'
    checkpoint = torch.load(path, weights_only=True)
    checkpoint['learner']['model']['models.action_value.head.bias'][0] = 100
    checkpoint['learner']['model']['models.action_value.head.bias'][1] = 10
    torch.save(checkpoint, path)
    payload = position()
    payload['board'][0][0] = 1
    payload['board'][1][1] = 1
    payload['board'][1][2] = -1
    with TestClient(create_app(configured_routes)) as client:
        response = client.post('/api/move/dqn', json=payload)
        assert response.status_code == 200, response.text
        assert response.json() == {'action': 1}
