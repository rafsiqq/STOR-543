# builtin
from dataclasses import dataclass

from src.rl.elements import Reward
from src.rl.plan.search import SearchDecision

# external

# internal


@dataclass
class MCTSDecision(SearchDecision):
    outcome: Reward | None = None
    
    def set_outcome(self, outcome: Reward):
        self.outcome = outcome
        
    def can_update(self) -> bool:
        return self.outcome is None