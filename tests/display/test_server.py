import pytest
from fastapi.testclient import TestClient

from src.display.server import create_app


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(config_dir=tmp_path)) as client:
        yield client


def position(board):
    return {"board": board, "current_player": 1, "stones_left": 1}


def test_move_uses_only_supplied_position(client):
    first = position([[1, -1], [0, -1]])
    second = position([[0, 1], [-1, 1]])
    for payload, action in [(first, 2), (second, 0), (first, 2)]:
        response = client.post('/api/move/random', json=payload)
        assert response.status_code == 200, response.text
        assert response.json() == {"action": action}


def test_repeated_requests_do_not_advance_game(client, tmp_path):
    payload = position([[0]])
    for _ in range(3):
        assert client.post('/api/move/random', json=payload).json() == {"action": 0}
    with TestClient(create_app(config_dir=tmp_path)) as other:
        assert other.post('/api/move/random', json=payload).json() == {"action": 0}


def test_full_board_has_no_suggestion(client):
    assert client.post('/api/move/random', json=position([[1]])).json() == {"action": None}


@pytest.mark.parametrize('size', [9, 13, 19])
def test_builtin_players_support_web_sizes_independent_of_training_size(client, size):
    methods = {method['id']: method for method in client.get('/api/methods').json()}
    assert size in methods['human']['board_sizes']
    assert size in methods['random']['board_sizes']
    board = [[1] * size for _ in range(size)]
    board[-1][-1] = 0
    response = client.post('/api/move/random', json=position(board))
    assert response.status_code == 200
    assert response.json() == {'action': size * size - 1}


def test_does_not_enforce_turn_history_or_check_wins(client):
    board = [[1] * 6 for _ in range(6)]
    board[5][5] = 0
    payload = {"board": board, "current_player": -1, "stones_left": 2}
    assert client.post('/api/move/random', json=payload).json() == {"action": 35}


@pytest.mark.parametrize('board', [[], [[]], [[0, 0]], [[0], [0, 0]], [[2]], [[True]], [[0.5]], [['0']], [[0] * 20] * 20])
def test_invalid_board_shape_or_values(client, board):
    assert client.post('/api/move/random', json=position(board)).status_code == 422


@pytest.mark.parametrize('field,value', [
    ('current_player', 0), ('current_player', True), ('current_player', '1'),
    ('stones_left', 0), ('stones_left', 3), ('stones_left', 1.5), ('stones_left', True),
])
def test_invalid_position_fields(client, field, value):
    payload = position([[0]])
    payload[field] = value
    assert client.post('/api/move/random', json=payload).status_code == 422


def test_only_expected_application_routes(client):
    assert {route.path for route in client.app.routes} == {'/', '/api/methods', '/api/move/{method_id}', '/static'}
    assert client.get('/api/state').status_code == 404
    assert client.post('/api/reset', json={}).status_code == 404
    assert client.post('/api/move', json={}).status_code == 404
    assert client.post('/api/move/unknown', json=position([[0]])).status_code == 404


def test_static_frontend(client):
    assert 'Connect6' in client.get('/').text
    for path, content_type in [('app.js', 'javascript'), ('game.js', 'javascript'), ('style.css', 'text/css')]:
        response = client.get(f'/static/{path}')
        assert response.status_code == 200
        assert content_type in response.headers['content-type']
