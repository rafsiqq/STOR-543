# builtin

# external
import torch

# internal
from src.rl.agent.agent import Agent
from src.rl.agent.selection import ActMode
from src.rl.elements import State
from src.rl.plan import Search, SearchDecision


class SearchAgent(Agent):
    
    def __init__(self, search: Search, *, generator: torch.Generator | None = None):
        super().__init__()
        
        self.search: Search = search
        self.generator = generator
    
    def act(self, state: State, *, mode: ActMode = "collect") -> SearchDecision:
        if mode not in ("collect", "evaluate"):
            raise ValueError(f"Unknown action mode: {mode!r}")
        
        result = self.search.search(state)
        action = result.best_action
        
        if mode == "collect":
            distribution = result.get_action_probabilities()
            actions = list(distribution)
            device = self.generator.device if self.generator is not None else "cpu"
            weights = torch.tensor(list(distribution.values()), dtype=torch.float64, device=device)
            if (
                not actions
                or not torch.isfinite(weights).all().item()
                or (weights < 0).any().item()
                or weights.sum().item() <= 0
            ):
                raise ValueError("Search probabilities must be finite, nonnegative, and have positive total")
            index = torch.multinomial(weights, 1, generator=self.generator).item()
            action = actions[index]
            
        return SearchDecision(action, result)
