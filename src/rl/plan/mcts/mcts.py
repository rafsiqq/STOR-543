# builtin
from abc import abstractmethod

# external

# internal
from src.rl.elements import State
from src.rl.environment import Simulator
from src.rl.plan.mcts.config import MCTSConfig
from src.rl.plan.mcts.evaluator import MCTSEvaluator
from src.rl.plan.mcts.result import MCTSResult
from src.rl.plan.mcts.tree.tree import MonteCarloTree
from src.rl.plan.search import Search


class MonteCarloTreeSearch(Search):
    def __init__(self, config: MCTSConfig, simulator: Simulator, evaluator: MCTSEvaluator):
        super().__init__()
        self.config: MCTSConfig = config
        self.simulator: Simulator = simulator
        self.evaluator: MCTSEvaluator = evaluator
        
    def search(self, current_state: State) -> MCTSResult:
        tree = MonteCarloTree(self.config, self.simulator, self.evaluator, current_state)
        
        return tree.search()