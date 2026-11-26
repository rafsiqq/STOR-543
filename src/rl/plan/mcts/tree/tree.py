# builtin 

# external

# internal
from src.rl.elements import State
from src.rl.plan.mcts.config import MCTSConfig
from src.rl.plan.mcts.decision import MCTSDecision


class MonteCarloTree:
    
    def __init__(self, config: MCTSConfig, root_state: State):
        pass
    
    def search(self) -> MCTSDecision:
        pass