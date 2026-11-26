# builtin 
from abc import ABC, abstractmethod

# external

# internal
from src.rl.elements import Action, State
from src.rl.environment import Simulator
from src.rl.plan.mcts.config import MCTSConfig
from src.rl.plan.mcts.evaluator import MCTSEvaluator
from src.rl.plan.mcts.result import MCTSResult
from src.rl.plan.mcts.tree.node import MonteCarloNode


class MonteCarloTree:
    
    def __init__(self, config: MCTSConfig, simulator: Simulator, evaluator: MCTSEvaluator, root_state: State):
        self.max_simulations: int = config.max_simulations
        self.root_state: State = root_state
        self.simulator: Simulator = simulator
        self.evaluator: MCTSEvaluator = evaluator
        
        evaluation = evaluator.evaluate(root_state)
        
        self.root_node = MonteCarloNode(root_state, evaluation.priors)
        self.nodes: dict[str, MonteCarloNode] = { self.root_node.get_id(): self.root_node }
    
    def search(self) -> MCTSResult:
        for _ in range(self.max_simulations):
            self.run_simulation()
        
        return MCTSResult(
            self.root_state, 
            self.root_node.get_best_action(), 
            self.root_node.get_action_probabilities(),
            self.root_node.get_action_visit_counts(),
        )
    
    def run_simulation(self):
        pass