import pytest
from fastapi.testclient import TestClient

from src.display.server import create_app


@pytest.fixture
def client():
    with TestClient(create_app()) as client:
        yield client


def place(client, action):
    response = client.post('/api/move', json={'action': action})
    assert response.status_code == 200, response.text
    return response.json()


def test_opening_and_two_stone_turns(client):
    initial = client.get('/api/state').json()
    assert (initial['size'], initial['current_player'], initial['stones_left']) == (19, 1, 1)
    for action, player, left in [(0, -1, 2), (19, -1, 1), (20, 1, 2)]:
        state = place(client, action)
        assert (state['current_player'], state['stones_left']) == (player, left)
    assert state == client.get('/api/state').json()
    assert set(initial) == set(state)


@pytest.mark.parametrize('action,status', [(0, 400), (361, 400), (-1, 422), (1.5, 422), (True, 422), ('1', 422)])
def test_invalid_moves_do_not_change_state(client, action, status):
    before = place(client, 0)
    response = client.post('/api/move', json={'action': action})
    assert response.status_code == status, response.text
    assert before == client.get('/api/state').json()


def test_reset(client):
    place(client, 0)
    response = client.post('/api/reset', json={'size': 9})
    assert response.status_code == 200
    state = response.json()
    assert len(state['board']) == 9
    assert (state['move_count'], state['history'], state['last_move']) == (0, [], None)
    assert state == client.get('/api/state').json()
    assert client.post('/api/reset', json={}).json()['size'] == 19


@pytest.mark.parametrize('size', [0, 20, 2.5, True])
def test_invalid_reset_leaves_game_unchanged(client, size):
    before = place(client, 0)
    assert client.post('/api/reset', json={'size': size}).status_code == 422
    assert before == client.get('/api/state').json()


def test_win_on_first_stone_ends_turn_immediately(client):
    client.post('/api/reset', json={'size': 9})
    # Black builds A1:F1; white's dispersed stones cannot form a line.
    for action in [0, 9, 11, 1, 2, 13, 15, 3, 4, 18, 20]:
        place(client, action)
    state = place(client, 5)
    assert state['done']
    assert (state['winner'], state['stones_left']) == (1, 1)
    assert client.post('/api/move', json={'action': 6}).status_code == 409
    assert state == client.get('/api/state').json()


def test_draw(client):
    client.post('/api/reset', json={'size': 1})
    state = place(client, 0)
    assert state['done']
    assert state['winner'] == 0


def test_static_frontend(client):
    assert 'Connect6' in client.get('/').text
    for path, content_type in [('app.js', 'javascript'), ('style.css', 'text/css')]:
        response = client.get(f'/static/{path}')
        assert response.status_code == 200
        assert content_type in response.headers['content-type']
