# builtin
from dataclasses import dataclass

# external
import pytest

# internal
from src.rl.elements import Action, Reward, State
from src.rl.environment import Simulator, StepResult
from src.rl.plan.mcts.adapter import LeafEvaluation, MCTSAdapter
from src.rl.plan.mcts.config import MCTSConfig
from src.rl.plan.mcts.mcts import MonteCarloTreeSearch
from src.rl.plan.mcts.tree.node import MonteCarloNode
from src.rl.plan.mcts.tree.tree import MonteCarloTree


@dataclass(frozen=True)
class Move(Action):
    name: str


class Position(State[str]):
    def __init__(self, key, actions=(), sign=1, terminal=False):
        self.key = key
        self.actions = list(actions)
        self.sign = sign
        super().__init__()
        self._terminal = terminal

    def _set_state_representation(self):
        self._representation = self.key

    def get_state_key(self):
        return self.key

    def get_valid_actions(self):
        return self.actions


@dataclass
class Outcome(Reward):
    value: float

    def get_reward_from(self, state, action):
        return self.value


class GraphSimulator(Simulator):
    def __init__(self, transitions):
        self.transitions = transitions
        self.calls = []

    def transition(self, state, action):
        assert action in state.get_valid_actions()
        self.calls.append((state.key, action))
        return self.transitions[state.key, action]


class FixedAdapter(MCTSAdapter):
    def __init__(self, evaluations):
        self.evaluations = evaluations
        self.evaluated = []
        self.processed_rewards = []

    def evaluate(self, state):
        assert not state.is_terminal()
        self.evaluated.append(state.key)
        return self.evaluations[state.key]

    def get_selection_sign(self, state):
        return state.sign

    def process_reward(self, reward):
        self.processed_rewards.append(reward.value)
        return reward.value


@pytest.mark.parametrize('sign', [1, -1])
def test_first_selection_uses_prior_and_unvisited_actions_are_safe(sign):
    a, b = Move('a'), Move('b')
    node = MonteCarloNode(Position('root', [a, b]), {a: 0.1, b: 0.9})
    assert node.decide_PUCT(sign) == b
    node.record(b, 0.0)
    assert node.decide_PUCT(sign) == b
    assert node.action_visit_counts[a] == 0


@pytest.mark.parametrize('sign, expected', [(1, 'b'), (-1, 'a')])
def test_selection_uses_mean_value_and_the_actors_objective(sign, expected):
    a, b = Move('a'), Move('b')
    node = MonteCarloNode(Position('root', [a, b]), {a: 0.99, b: 0.01})
    for _ in range(10):
        node.record(a, 0.2)
    node.record(b, 0.9)
    assert node.decide_PUCT(sign) == Move(expected)


@pytest.mark.parametrize('sign', [1, -1])
def test_exploration_favors_underexplored_actions_for_both_players(sign):
    a, b = Move('a'), Move('b')
    node = MonteCarloNode(Position('root', [a, b]), {a: 0.5, b: 0.5})
    for _ in range(9):
        node.record(a, 0.0)
    node.record(b, 0.0)
    assert node.decide_PUCT(sign) == b


def test_expansion_stops_at_one_new_node_and_backup_preserves_fixed_perspective():
    move = Move('next')
    root = Position('root', [move], sign=1)
    middle = Position('middle', [move], sign=1)
    leaf = Position('leaf', [move], sign=-1)
    terminal = Position('terminal', terminal=True)
    simulator = GraphSimulator({
        ('root', move): StepResult(middle, Outcome(0), False, False),
        ('middle', move): StepResult(leaf, Outcome(0), False, False),
        ('leaf', move): StepResult(terminal, Outcome(-1), True, False),
    })
    adapter = FixedAdapter({
        'root': LeafEvaluation(0, {move: 1.0}),
        'middle': LeafEvaluation(0.25, {move: 1.0}),
        'leaf': LeafEvaluation(-0.5, {move: 1.0}),
    })
    tree = MonteCarloTree(MCTSConfig(3), simulator, adapter, root)

    tree.run_simulation()
    assert simulator.calls == [('root', move)]
    assert tree.root_node.action_value_sums[move] == 0.25
    assert tree.nodes['middle'].action_visit_counts[move] == 0

    tree.run_simulation()
    assert tree.root_node.action_visit_counts[move] == 2
    assert tree.root_node.action_value_sums[move] == -0.25
    assert tree.nodes['middle'].action_value_sums[move] == -0.5

    tree.run_simulation()
    assert adapter.evaluated == ['root', 'middle', 'leaf']
    assert adapter.processed_rewards == [-1]
    for key, count, total in [('root', 3, -1.25), ('middle', 2, -1.5), ('leaf', 1, -1)]:
        assert tree.nodes[key].action_visit_counts[move] == count
        assert tree.nodes[key].action_value_sums[move] == total
    assert 'terminal' not in tree.nodes


def test_transpositions_share_nodes_but_only_traversed_edges_are_updated(monkeypatch):
    a, b, onward = Move('a'), Move('b'), Move('onward')
    root = Position('root', [a, b])
    left, right = Position('left', [onward]), Position('right', [onward])
    simulator = GraphSimulator({
        ('root', a): StepResult(left, Outcome(0), False, False),
        ('root', b): StepResult(right, Outcome(0), False, False),
        ('left', onward): StepResult(Position('shared', [onward]), Outcome(0), False, False),
        ('right', onward): StepResult(Position('shared', [onward]), Outcome(0), False, False),
        ('shared', onward): StepResult(Position('end', terminal=True), Outcome(1), True, False),
    })
    adapter = FixedAdapter({
        'root': LeafEvaluation(0, {a: 0.5, b: 0.5}),
        'left': LeafEvaluation(0, {onward: 1.0}),
        'right': LeafEvaluation(0, {onward: 1.0}),
        'shared': LeafEvaluation(0.5, {onward: 1.0}),
    })
    tree = MonteCarloTree(MCTSConfig(4), simulator, adapter, root)
    choices = iter([a, b, a, b])
    monkeypatch.setattr(tree.root_node, 'decide_PUCT', lambda sign: next(choices))
    result = tree.search()

    assert adapter.evaluated.count('shared') == 1
    assert set(tree.nodes) == {'root', 'left', 'right', 'shared'}
    assert tree.nodes['left'].action_value_sums[onward] == 0.5
    assert tree.nodes['right'].action_value_sums[onward] == 1.0
    assert tree.nodes['shared'].action_visit_counts[onward] == 1
    assert result.action_visit_counts == {a: 2, b: 2}
    assert result.action_probabilities == {a: 0.5, b: 0.5}


@pytest.mark.parametrize('terminated, expected', [(False, 0.7), (True, -1.0)])
def test_truncation_bootstraps_but_termination_takes_precedence(terminated, expected):
    move = Move('next')
    root = Position('root', [move])
    final = Position('final', terminal=terminated)
    simulator = GraphSimulator({
        ('root', move): StepResult(final, Outcome(-1), terminated, True),
    })
    adapter = FixedAdapter({
        'root': LeafEvaluation(0, {move: 1.0}),
        'final': LeafEvaluation(0.7, {}),
    })
    result = MonteCarloTreeSearch(MCTSConfig(1), simulator, adapter).search(root)
    assert result.best_action == move
    assert result.action_probabilities == {move: 1.0}
    assert result.action_visit_counts == {move: 1}
    assert adapter.evaluated == (['root'] if terminated else ['root', 'final'])
    assert adapter.processed_rewards == ([-1] if terminated else [])

    tree = MonteCarloTree(MCTSConfig(1), simulator, adapter, root)
    tree.run_simulation()
    assert tree.root_node.action_value_sums[move] == expected
