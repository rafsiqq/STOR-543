# builtin 

# external

# internal
from src.rl.elements import State
from src.rl.environment import Simulator
from src.rl.plan.mcts.config import MCTSConfig
from src.rl.plan.mcts.result import MCTSResult


class MonteCarloTree:
    
    def __init__(self, config: MCTSConfig, simulator: Simulator, root_state: State):
        pass
    
    def search(self) -> MCTSResult:
        pass