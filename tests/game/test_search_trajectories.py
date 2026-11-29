# builtin
from dataclasses import replace

# external
import numpy as np
import pytest
import torch

# internal
from src.game.collect import GameCollector, GameSearchTrajectoryAdapter
from src.game.constants import BOARD_SIZE
from src.game.elements import GameAction, GameState
from src.game.environment import GameEnvironment, GameSimulator
from src.game.learn import GameSearchSampleEncoder
from src.game.models import build_model
from src.game.plan.mcts_adapter import Connect6MCTSAdapter
from src.rl.agent.search_agent import SearchAgent
from src.rl.plan import Search
from src.rl.plan.mcts import LeafEvaluation, MCTSAdapter, MCTSConfig, MCTSResult, MonteCarloTreeSearch


class ScriptedSearch(Search):
    def __init__(self, moves):
        self.moves = iter(moves)

    def search(self, state):
        action = GameAction(state.get_player_index(), next(self.moves))
        other = next(candidate for candidate in state.get_valid_actions() if candidate != action)
        return MCTSResult(state, action, {action: 0.75, other: 0.25}, {action: 3, other: 1})


def winning_collector(winner=1, winning_stone=1):
    players = [1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2]
    last_step = {(1, 1): 11, (1, 2): 12, (2, 1): 13, (2, 2): 10}[winner, winning_stone]
    opponents = iter([(4, 0), (4, 2), (4, 4), (6, 0), (6, 2), (6, 4), (8, 0)])
    own_count = 0
    moves = []
    for step, player in enumerate(players[:last_step + 1]):
        if player != winner:
            moves.append(next(opponents))
        elif step == last_step:
            moves.append((0, 5))
        else:
            moves.append((0, own_count) if own_count < 5 else (2, 10))
            own_count += 1
    collector = GameCollector(SearchAgent(ScriptedSearch(moves)))
    collector.reset()
    return collector


@pytest.mark.parametrize('winner', [1, 2])
@pytest.mark.parametrize('winning_stone', [1, 2])
def test_complete_games_label_every_placement_from_its_actors_perspective(winner, winning_stone):
    collector = winning_collector(winner, winning_stone)
    collector.collect_trajectory(lambda steps, state: False, mode='evaluate')
    samples = collector.get_trajectory(GameSearchTrajectoryAdapter())
    assert collector.environment.current_state.get_win_index() == winner
    assert len(samples) == len(collector.trajectory)
    for index, (sample, record) in enumerate(zip(samples, collector.trajectory)):
        assert sample.state is record.state
        assert sample.decision_index == index
        assert sample.player_index == record.state.get_player_index()
        assert sample.outcome == (1.0 if sample.player_index == winner else -1.0)
        target = record.decision.search_result.action_probabilities
        assert sample.policy_target == target
        assert sample.policy_target is not target
        assert len(sample.policy_target) == 2
    target = collector.trajectory[0].decision.search_result.action_probabilities
    target.clear()
    assert len(samples[0].policy_target) == 2


def test_collection_cutoffs_wait_for_outcomes_without_losing_earlier_positions():
    collector = winning_collector()
    adapter = GameSearchTrajectoryAdapter()
    assert adapter.adapt_records([]) == []
    collector.collect_trajectory(lambda steps, state: steps >= 3, mode='evaluate')
    assert collector.get_trajectory(adapter) == []
    collector.collect_trajectory(lambda steps, state: False, mode='evaluate')
    assert len(collector.get_trajectory(adapter)) == len(collector.trajectory)


def test_truncated_games_do_not_generate_draw_labels():
    collector = winning_collector()
    collector.collect_trajectory(lambda steps, state: steps >= 3, mode='evaluate')
    records = collector.trajectory.copy()
    records[-1] = replace(records[-1], result=replace(records[-1].result, truncated=True))
    assert GameSearchTrajectoryAdapter().adapt_records(records) == []


class SmallBoardEnvironment(GameEnvironment):
    def reset(self):
        self.current_state = GameState(np.zeros((3, 3), dtype=np.int8))
        self.truncated = False
        return self.current_state


class UniformAdapter(MCTSAdapter):
    def evaluate(self, state):
        actions = state.get_valid_actions()
        return LeafEvaluation(0.0, {action: 1 / len(actions) for action in actions})

    def get_selection_sign(self, state):
        return 1 if state.get_player_index() == 1 else -1

    def process_reward(self, reward):
        return reward.get_reward_for(1)


def test_actual_mcts_and_sampling_collect_a_complete_draw():
    search = MonteCarloTreeSearch(MCTSConfig(4), GameSimulator(), UniformAdapter())
    agent = SearchAgent(search, generator=torch.Generator().manual_seed(543))
    collector = GameCollector(agent, SmallBoardEnvironment())
    collector.reset()
    collector.collect_trajectory(lambda steps, state: False)
    samples = collector.get_trajectory(GameSearchTrajectoryAdapter())
    assert len(samples) == 9
    assert collector.environment.current_state.is_terminal()
    assert collector.environment.current_state.get_win_index() is None
    for sample in samples:
        assert sample.outcome == 0.0
        assert sum(sample.policy_target.values()) == pytest.approx(1.0)
        assert set(sample.policy_target) == set(sample.state.get_valid_actions())


def test_connect6_model_collects_a_complete_self_play_game():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(543)
        model = build_model('alphazero', 'feedforward')
    weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    adapter = Connect6MCTSAdapter(reference_player=1, evaluator_model=model)
    simulations = 4
    search = MonteCarloTreeSearch(MCTSConfig(simulations), GameSimulator(), adapter)
    agent = SearchAgent(search, generator=torch.Generator().manual_seed(543))
    collector = GameCollector(agent)
    initial = collector.reset()

    records = collector.collect_trajectory(lambda steps, state: False)
    samples = collector.get_trajectory(GameSearchTrajectoryAdapter())

    final = collector.environment.current_state
    assert final.is_terminal()
    assert records[-1].result.terminated
    assert not records[-1].result.truncated
    assert 1 <= len(samples) == len(records) <= BOARD_SIZE ** 2
    assert {sample.player_index for sample in samples} == {1, 2}
    assert np.count_nonzero(initial.board) == 0
    winner = final.get_win_index()
    for index, (record, sample) in enumerate(zip(records, samples)):
        action = record.decision.action_taken
        result = record.decision.search_result
        assert action in record.state.get_valid_actions()
        assert result.action_visit_counts[action] > 0
        assert sum(result.action_visit_counts.values()) == simulations
        assert sample.decision_index == index
        assert sample.state is record.state
        assert sample.player_index == action.player_index
        assert sample.policy_target == result.action_probabilities
        assert set(sample.policy_target) == set(record.state.get_valid_actions())
        assert sum(sample.policy_target.values()) == pytest.approx(1.0)
        assert all(np.isfinite(value) and value >= 0 for value in sample.policy_target.values())
        expected = 0.0 if winner is None else (1.0 if sample.player_index == winner else -1.0)
        assert sample.outcome == expected
    assert model.training
    assert all(parameter.grad is None for parameter in model.parameters())
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, weights[name])
    batch = GameSearchSampleEncoder().encode_batch(samples)
    prediction = model(batch.observations)
    assert prediction.policy_logits.shape == batch.policy_targets.shape
    assert prediction.values.shape == batch.outcomes.shape
    assert batch.outcomes.tolist() == [sample.outcome for sample in samples]
    assert torch.allclose(batch.policy_targets.sum(dim=1), torch.ones(len(samples)))
    assert torch.count_nonzero(batch.policy_targets[~batch.legal_masks]).item() == 0


@pytest.mark.parametrize('failure', ['illegal', 'negative', 'nan', 'unnormalized', 'wrong_state'])
def test_invalid_search_targets_are_rejected(failure):
    collector = winning_collector()
    collector.collect_trajectory(lambda steps, state: False, mode='evaluate')
    result = collector.trajectory[1].decision.search_result
    action = next(iter(result.action_probabilities))
    if failure == 'illegal':
        result.action_probabilities = {GameAction(2, (0, 0)): 1.0}
    elif failure == 'wrong_state':
        result.starting_state = GameState()
    else:
        result.action_probabilities = {action: {'negative': -1, 'nan': float('nan'), 'unnormalized': 0.5}[failure]}
    with pytest.raises(ValueError):
        collector.get_trajectory(GameSearchTrajectoryAdapter())


def test_mixed_game_records_are_rejected():
    collector = winning_collector()
    collector.collect_trajectory(lambda steps, state: False, mode='evaluate')
    with pytest.raises(ValueError, match='single game'):
        GameSearchTrajectoryAdapter().adapt_records(collector.trajectory * 2)
