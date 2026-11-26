# builtin 
from abc import ABC, abstractmethod

# external

# internal
from src.rl.elements import State
from src.rl.environment import Simulator
from src.rl.plan.mcts.config import MCTSConfig
from src.rl.plan.mcts.evaluator import MCTSEvaluator
from src.rl.plan.mcts.result import MCTSResult


class MonteCarloTree:
    
    def __init__(self, config: MCTSConfig, simulator: Simulator, evaluator: MCTSEvaluator, root_state: State):
        pass
    
    def search(self) -> MCTSResult:
        pass