# builtin
from abc import ABC, abstractmethod
from dataclasses import dataclass

# external

# internal
from src.rl.elements import Action, State


@dataclass
class SearchDecision:
    starting_state: State
    action_scores: dict[Action, float]
    

class Search(ABC):
    
    @abstractmethod
    def search(self, current_state: State) -> SearchDecision:
        pass