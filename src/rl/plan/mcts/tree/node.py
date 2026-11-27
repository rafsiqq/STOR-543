# builtin
import math
from typing import Literal

# external

# internal
from src.rl.elements import Action, State

C_PUCT = 1.0

class MonteCarloNode: 
    def __init__(self, state: State, priors: dict[Action, float]):
        self.id: str = state.get_state_key()
        self.state: State = state
        
        self.action_priors: dict[Action, float] = priors
        self.action_visit_counts: dict[Action, int] = { action: 0 for action in priors.keys()}
        self.action_value_sums: dict[Action, float] = { action: 0.0 for action in priors.keys()}
    
    def get_id(self) -> str:
        return self.id
    
    def get_best_action(self) -> Action:
        return max(self.action_visit_counts, key=self.action_visit_counts.get)
    
    def get_action_visit_counts(self) -> dict[Action, int]:
        return self.action_visit_counts
    
    def get_action_probabilities(self) -> dict[Action, float]:
        total_visits = sum(self.action_visit_counts.values())
        if total_visits == 0:
            raise RuntimeError("Tried to access action probability of unexplored Monte Carlo tree node")
        
        return { action: count / total_visits for (action, count) in self.action_visit_counts.items()}
    
    def decide_PUCT(self, sign: Literal[1, -1]) -> Action:
        total_visits: int = sum(self.action_visit_counts.values())
        if total_visits == 0: 
            return max(self.action_priors, key=self.action_priors.get)
        
        value_averages: dict[Action, float] = { 
            action: ((self.action_value_sums[action] / visits) if visits > 0 else 0.0)
            for (action, visits) in self.action_visit_counts.items()
        }

        puct_scores: dict[Action, float] = {
            action: value_averages[action] + sign * C_PUCT * self.action_priors[action] * math.sqrt(total_visits) / (1 + visits)
            for (action, visits) in self.action_visit_counts.items() 
        }
        
        if sign == 1:
            return max(puct_scores, key=puct_scores.get)
        return min(puct_scores, key=puct_scores.get)
        
    def record(self, action: Action, value: float):
        self.action_value_sums[action] += value
        self.action_visit_counts[action] += 1
