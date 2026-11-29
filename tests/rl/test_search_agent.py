# builtin
from collections import Counter

# external
import pytest
import torch

# internal
from src.game.elements import GameState
from src.rl.agent.search_agent import SearchAgent
from src.rl.plan import Search, SearchResult
from src.rl.plan.mcts import MCTSResult


class FixedSearch(Search):
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def search(self, current_state):
        self.calls += 1
        return self.result


def make_result():
    state = GameState()
    a, b, c = state.get_valid_actions()[:3]
    return MCTSResult(state, a, {a: 0.75, b: 0.25, c: 0.0}, {a: 3, b: 1, c: 0})


def test_collection_samples_search_distribution_without_changing_targets():
    result = make_result()
    agent = SearchAgent(FixedSearch(result), generator=torch.Generator().manual_seed(543))
    counts = Counter()
    for _ in range(2000):
        decision = agent.act(result.starting_state)
        assert decision.search_result is result
        counts[decision.action_taken] += 1
    a, b, c = result.action_probabilities
    assert counts[a] / 2000 == pytest.approx(0.75, abs=0.04)
    assert counts[b] / 2000 == pytest.approx(0.25, abs=0.04)
    assert counts[c] == 0
    assert result.action_probabilities == {a: 0.75, b: 0.25, c: 0.0}
    assert result.action_visit_counts == {a: 3, b: 1, c: 0}


def test_evaluation_chooses_best_action_without_consuming_sampling_rng():
    result = make_result()
    generator = torch.Generator().manual_seed(543)
    before = generator.get_state().clone()
    decision = SearchAgent(FixedSearch(result), generator=generator).act(
        result.starting_state, mode="evaluate"
    )
    assert decision.action_taken == result.best_action
    assert decision.search_result is result
    assert torch.equal(generator.get_state(), before)


def test_seeded_sampling_is_reproducible():
    result = make_result()
    agents = [
        SearchAgent(FixedSearch(result), generator=torch.Generator().manual_seed(543))
        for _ in range(2)
    ]
    sequences = [[agent.act(result.starting_state).action_taken for _ in range(30)] for agent in agents]
    assert sequences[0] == sequences[1]


def test_generic_search_without_a_distribution_remains_deterministic():
    state = GameState()
    action = state.get_valid_actions()[0]
    result = SearchResult(state, action)
    assert SearchAgent(FixedSearch(result)).act(state).action_taken == action


@pytest.mark.parametrize('weights', [[], [-1.0, 2.0], [0.0, 0.0], [float('nan')], [float('inf')]])
def test_invalid_distributions_fail_explicitly(weights):
    result = make_result()
    result.action_probabilities = dict(zip(result.starting_state.get_valid_actions(), weights))
    with pytest.raises(ValueError, match='Search probabilities'):
        SearchAgent(FixedSearch(result)).act(result.starting_state)


def test_invalid_mode_fails_before_search():
    search = FixedSearch(make_result())
    with pytest.raises(ValueError, match='Unknown action mode'):
        SearchAgent(search).act(search.result.starting_state, mode='invalid')
    assert search.calls == 0
