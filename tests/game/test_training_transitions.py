"""Behavioral regression tests for per-player training transitions.

The recording agent isolates scheduling and terminal credit from model quality,
gradients, and whether the SARSA bootstrap action is sampled independently.
"""

from dataclasses import dataclass
from unittest.mock import Mock

import numpy as np
import pytest

from src.game.constants import DRAW_REWARD, LOSS_REWARD, WIN_REWARD
from src.game.elements import GameAction, GameState
from src.game.environment import GameEnvironment
from src.game.train import GameTrainer


@dataclass
class Update:
    old_state: GameState
    action: GameAction
    new_state: GameState
    reward: float
    player: int
    next_action: GameAction | None


class RecordingAgent:
    def __init__(self, moves):
        self.moves = iter(moves)
        self.executed = []
        self.updates = []
        self.player = 1

    def reset(self):
        pass

    def set_player_index(self, player):
        self.player = player

    def decide_train(self, state):
        assert self.player == state.get_player_index(), 'Trainer selected the wrong player'
        action = GameAction(self.player, next(self.moves))
        self.executed.append((state, action))
        return action

    def improve(self, old_state, action, new_state, reward, next_action):
        self.updates.append(Update(
            old_state, action, new_state, reward.get_reward_from(old_state, action), self.player, next_action,
        ))
        return {}


class DrawEnvironment(GameEnvironment):
    def reset(self):
        # A 3x3 board cannot contain a six-stone line, so filling it is a draw.
        self.current_state = GameState(np.zeros((3, 3)))
        self.history = [self.current_state]
        return self.current_state


def run_episode(moves, *, draw=False):
    trainer = GameTrainer.__new__(GameTrainer)
    trainer._agent = RecordingAgent(moves)
    trainer._environment = DrawEnvironment() if draw else GameEnvironment()
    trainer._logger = Mock()
    trainer.train_episode = 1
    # Run the actual inherited episode loop and GameTrainer hooks, without
    # initializing weights, creating output directories, or saving results.
    trainer.run_train_episode()
    assert next(trainer._agent.moves, None) is None, 'Game ended before the script finished'
    return trainer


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
    return [update for update in agent.updates if update.old_state is state and update.action == action]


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
        assert update.new_state is expected_next, f'Action {index} must lead to that player\'s next decision or termination'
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
    assert matches[0].new_state is second_white_state
    assert matches[0].reward == 0.0


def test_last_stone_waits_through_both_opponent_stones():
    trainer = run_episode(winning_moves(1, 1))
    agent = trainer._agent
    state, action = agent.executed[2]  # White's second stone.
    next_state, next_action = agent.executed[5]  # After both Black stones.
    assert action.player_index == next_action.player_index == 2
    matches = updates_for(agent, state, action)
    assert len(matches) == 1
    assert matches[0].new_state is next_state
    assert matches[0].reward == 0.0
    assert matches[0].player == 2


def test_opening_action_waits_through_whites_first_turn():
    trainer = run_episode(winning_moves(1, 1))
    state, action = trainer._agent.executed[0]
    matches = updates_for(trainer._agent, state, action)
    assert len(matches) == 1
    assert matches[0].new_state is trainer._agent.executed[3][0]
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
    assert matches[0].new_state is trainer._environment.current_state
    assert matches[0].reward == LOSS_REWARD, 'Opponent winning must produce a loss, not the stored zero reward'
    assert matches[0].player == loser


@pytest.mark.parametrize('winner', [1, 2])
@pytest.mark.parametrize('winning_stone', [1, 2])
def test_winning_action_receives_terminal_win(winner, winning_stone):
    trainer = run_episode(winning_moves(winner, winning_stone))
    state, action = trainer._agent.executed[-1]
    matches = updates_for(trainer._agent, state, action)
    assert len(matches) == 1
    assert matches[0].new_state is trainer._environment.current_state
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
    assert matches[0].new_state is trainer._environment.current_state
    assert matches[0].reward == DRAW_REWARD
    assert matches[0].player == player


@pytest.mark.parametrize('winner', [1, 2])
def test_episode_logs_rewards_for_both_players(winner):
    trainer = run_episode(winning_moves(winner, 1))
    metrics = {call.args[0]: call.args[1] for call in trainer._logger.log_scalar.call_args_list}
    assert metrics[f'episode_reward/player_{winner}'] == WIN_REWARD
    assert metrics[f'episode_reward/player_{3 - winner}'] == LOSS_REWARD
    assert metrics['episode_length'] == len(trainer._agent.executed)


def test_draw_logs_zero_reward_for_both_players():
    trainer = run_episode([(row, col) for row in range(3) for col in range(3)], draw=True)
    metrics = {call.args[0]: call.args[1] for call in trainer._logger.log_scalar.call_args_list}
    assert metrics['episode_reward/player_1'] == 0.0
    assert metrics['episode_reward/player_2'] == 0.0
