# builtin

# external

# internal
from src.rl.elements import State
from src.rl.plan.mcts.config import MCTSConfig
from src.rl.plan.mcts.decision import MCTSDecision
from src.rl.plan.search import Search


class MonteCarloTreeSearch(Search):
    def __init__(self, config: MCTSConfig):
        super().__init__()
        self.config: MCTSConfig = config
        
    def search(self, current_state: State) -> MCTSDecision:
        tree = MonteCarloTree(self.config, current_state)
        
        return tree.search()