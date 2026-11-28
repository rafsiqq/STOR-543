# builtin
from dataclasses import dataclass
from types import SimpleNamespace

# external
import numpy as np
import pytest
import torch

# internal
from src.game.constants import BOARD_SIZE, DRAW_REWARD, LOSS_REWARD, WIN_REWARD
from src.game.elements import GameAction, GameState
from src.game.environment import GameEnvironment
from src.rl.collect import Collector
from src.rl.experience import Decision
from src.game.collect import GameTrajectoryAdapter, GameTransition
from src.game.learn import GameTransitionEncoder


@dataclass
class Update:
    state: GameState
    action: GameAction
    reward: float
    next_state: GameState
    next_action: GameAction | None
    player: int


class RecordingAgent:
    def __init__(self, moves):
        self.moves = iter(moves)
        self.executed = []
        self.updates = []

    def act(self, state, *, mode="collect"):
        action = GameAction(state.get_player_index(), next(self.moves))
        self.executed.append((state, action))
        return Decision(action)


class DrawEnvironment(GameEnvironment):
    def reset(self):
        self.current_state = GameState(np.zeros((3, 3)))
        self.truncated = False
        return self.current_state


def run_episode(moves, *, draw=False):
    agent = RecordingAgent(moves)
    environment = DrawEnvironment() if draw else GameEnvironment()
    collector = Collector(environment, agent)
    collector.reset()
    collector.collect_trajectory(lambda steps, state: False)
    transitions = collector.get_trajectory(GameTrajectoryAdapter())
    agent.updates = [Update(
        transition.state,
        transition.decision.action_taken,
        transition.reward,
        transition.next_state,
        transition.next_decision.action_taken if transition.next_decision else None,
        transition.player_index,
    ) for transition in transitions]
    assert next(agent.moves, None) is None
    return SimpleNamespace(_agent=agent, _environment=environment)


def winning_moves(winner, winning_stone):
    # Winning placements are scripted independently of GameState's turn logic.
    players = [1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2]
    last_step = {(1, 1): 11, (1, 2): 12, (2, 1): 13, (2, 2): 10}[winner, winning_stone]
    opponent_moves = iter([(4, 0), (4, 2), (4, 4), (6, 0), (6, 2), (6, 4), (8, 0)])
    own_count = 0
    moves = []
    for step, player in enumerate(players[:last_step + 1]):
        if player != winner:
            moves.append(next(opponent_moves))
        elif step == last_step:
            moves.append((0, 5))
        else:
            moves.append((0, own_count) if own_count < 5 else (2, 10))
            own_count += 1
    return moves


def updates_for(agent, state, action):
    return [update for update in agent.updates if update.state is state and update.action == action]


def assert_complete_trajectory(trainer):
    agent = trainer._agent
    final_state = trainer._environment.current_state
    assert final_state.is_terminal()
    assert len(agent.updates) == len(agent.executed), 'Every executed action must receive exactly one update'
    for index, (state, action) in enumerate(agent.executed):
        matches = updates_for(agent, state, action)
        assert len(matches) == 1, f'Action {index} for player {action.player_index} was dropped or updated twice'
        update = matches[0]
        next_pair = next(
            ((next_state, next_action) for next_state, next_action in agent.executed[index + 1:]
             if next_action.player_index == action.player_index),
            None,
        )
        expected_next = next_pair[0] if next_pair is not None else final_state
        assert update.next_state is expected_next, f'Action {index} must lead to that player\'s next decision or termination'
        assert update.next_action is (next_pair[1] if next_pair is not None else None)
        assert update.player == action.player_index, 'Update used the opponent\'s perspective'
        winner = final_state.get_win_index()
        expected_reward = 0.0
        if next_pair is None:
            expected_reward = DRAW_REWARD if winner is None else (
                WIN_REWARD if action.player_index == winner else LOSS_REWARD
            )
        assert update.reward == expected_reward


def test_first_stone_leads_to_same_players_second_decision():
    trainer = run_episode(winning_moves(1, 1))
    agent = trainer._agent
    first_white_state, first_white_action = agent.executed[1]
    second_white_state, second_white_action = agent.executed[2]
    assert first_white_action.player_index == second_white_action.player_index == 2
    matches = updates_for(agent, first_white_state, first_white_action)
    assert len(matches) == 1, 'White\'s first stone was overwritten before it received an update'
    assert matches[0].next_state is second_white_state
    assert matches[0].reward == 0.0


def test_last_stone_waits_through_both_opponent_stones():
    trainer = run_episode(winning_moves(1, 1))
    agent = trainer._agent
    state, action = agent.executed[2]  # White's second stone.
    next_state, next_action = agent.executed[5]  # After both Black stones.
    assert action.player_index == next_action.player_index == 2
    matches = updates_for(agent, state, action)
    assert len(matches) == 1
    assert matches[0].next_state is next_state
    assert matches[0].reward == 0.0
    assert matches[0].player == 2


def test_opening_action_waits_through_whites_first_turn():
    trainer = run_episode(winning_moves(1, 1))
    state, action = trainer._agent.executed[0]
    matches = updates_for(trainer._agent, state, action)
    assert len(matches) == 1
    assert matches[0].next_state is trainer._agent.executed[3][0]
    assert matches[0].reward == 0.0
    assert matches[0].player == 1


@pytest.mark.parametrize('winner', [1, 2])
@pytest.mark.parametrize('winning_stone', [1, 2])
def test_every_action_receives_the_correct_per_player_transition(winner, winning_stone):
    trainer = run_episode(winning_moves(winner, winning_stone))
    assert trainer._environment.current_state.get_win_index() == winner
    assert_complete_trajectory(trainer)


@pytest.mark.parametrize('winner', [1, 2])
@pytest.mark.parametrize('winning_stone', [1, 2])
def test_losers_last_action_receives_terminal_loss(winner, winning_stone):
    trainer = run_episode(winning_moves(winner, winning_stone))
    agent = trainer._agent
    loser = 3 - winner
    state, action = next((state, action) for state, action in reversed(agent.executed) if action.player_index == loser)
    matches = updates_for(agent, state, action)
    assert len(matches) == 1, 'Losing player never received their final update'
    assert matches[0].next_state is trainer._environment.current_state
    assert matches[0].reward == LOSS_REWARD, 'Opponent winning must produce a loss, not the stored zero reward'
    assert matches[0].player == loser


@pytest.mark.parametrize('winner', [1, 2])
@pytest.mark.parametrize('winning_stone', [1, 2])
def test_winning_action_receives_terminal_win(winner, winning_stone):
    trainer = run_episode(winning_moves(winner, winning_stone))
    state, action = trainer._agent.executed[-1]
    matches = updates_for(trainer._agent, state, action)
    assert len(matches) == 1
    assert matches[0].next_state is trainer._environment.current_state
    assert matches[0].reward == WIN_REWARD
    assert matches[0].player == winner


def test_draw_updates_every_action_and_finishes_both_players_with_zero_reward():
    trainer = run_episode([(row, col) for row in range(3) for col in range(3)], draw=True)
    assert trainer._environment.current_state.get_win_index() is None
    assert_complete_trajectory(trainer)


@pytest.mark.parametrize('player', [1, 2])
def test_each_players_last_action_receives_terminal_draw(player):
    trainer = run_episode([(row, col) for row in range(3) for col in range(3)], draw=True)
    agent = trainer._agent
    state, action = next((state, action) for state, action in reversed(agent.executed) if action.player_index == player)
    matches = updates_for(agent, state, action)
    assert len(matches) == 1
    assert matches[0].next_state is trainer._environment.current_state
    assert matches[0].reward == DRAW_REWARD
    assert matches[0].player == player


def test_collection_cutoff_keeps_pending_player_intervals():
    collector = Collector(GameEnvironment(), RecordingAgent(winning_moves(1, 1)))
    collector.reset()
    adapter = GameTrajectoryAdapter()
    collector.collect_trajectory(lambda steps, state: steps >= 2)
    first = collector.get_trajectory(adapter)
    assert len(first) == 1
    assert first[0].player_index == 2
    assert first[0].next_decision is None
    assert not first[0].terminated and not first[0].truncated
    collector.collect_trajectory(lambda steps, state: steps >= 2)
    transitions = collector.get_trajectory(adapter)
    opening = next(item for item in transitions if item.decision_index == 0)
    assert opening.environment_steps == 3
    assert opening.decision_steps == 1
    assert opening.next_decision.action_taken is collector.trajectory[3].decision.action_taken
    white = next(item for item in transitions if item.decision_index == 1)
    assert white.next_decision.action_taken is collector.trajectory[2].decision.action_taken


def test_transition_encoder_adds_next_state_legal_mask():
    state = GameState()
    next_board = np.zeros((BOARD_SIZE, BOARD_SIZE))
    next_board[0, 0] = 1
    next_state = GameState(next_board)
    transition = GameTransition(
        state=state,
        decision=Decision(GameAction(1, (0, 0))),
        reward=0.0,
        next_state=next_state,
        player_index=1,
        terminated=False,
        truncated=False,
        environment_steps=1,
        decision_index=0,
    )
    encoded = GameTransitionEncoder().encode(transition, episode_id=1)
    expected = torch.tensor(next_state.get_legal_action_mask())
    assert torch.equal(encoded.next_legal_mask, expected)


def test_transition_encoder_terminal_next_mask_is_all_false():
    state = GameState()
    next_board = np.ones((BOARD_SIZE, BOARD_SIZE))
    next_state = GameState(next_board)
    transition = GameTransition(
        state=state,
        decision=Decision(GameAction(1, (0, 0))),
        reward=1.0,
        next_state=next_state,
        player_index=1,
        terminated=True,
        truncated=False,
        environment_steps=1,
        decision_index=0,
    )
    encoded = GameTransitionEncoder().encode(transition, episode_id=1)
    assert not encoded.next_legal_mask.any()
