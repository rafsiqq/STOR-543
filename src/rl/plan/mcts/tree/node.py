# builtin
import uuid

# external

# internal
from src.rl.elements import Action, State


class MonteCarloNode: 
    def __init__(self, state: State, priors: dict[Action, float]):
        self.id: uuid.UUID = uuid.uuid4()
        self.state: State = state
        
        self.action_priors: dict[Action, float] = priors
        self.action_visit_counts: dict[Action, int] = { action: 0 for action in priors.keys()}
        self.action_value_sums: dict[Action, float] = { action: 0.0 for action in priors.keys()}
    
    
    def get_id(self) -> str:
        return self.id.hex
    
    def get_best_action(self) -> Action:
        return max(self.action_visit_counts, key=self.action_visit_counts.get)
    
    def get_action_visit_counts(self) -> dict[Action, int]:
        return self.action_visit_counts
    
    def get_action_probabilities(self) -> dict[Action, float]:
        total_visits = sum(self.action_visit_counts.values())
        if total_visits == 0:
            raise RuntimeError("Tried to access action probability of unexplored Monte Carlo tree node")
        
        return { action: count / total_visits for (action, count) in self.action_visit_counts.items()}