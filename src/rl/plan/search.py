# builtin
from abc import ABC, abstractmethod
from dataclasses import dataclass

# external

# internal
from src.rl.elements import Action, State
from src.rl.experience import Decision


@dataclass
class SearchResult:
    starting_state: State
    best_action: Action

    def get_action_probabilities(self) -> dict[Action, float]:
        return {self.best_action: 1.0}
    
@dataclass(frozen=True)
class SearchDecision(Decision):
    search_result: SearchResult


class Search(ABC):
    
    @abstractmethod
    def search(self, current_state: State) -> SearchResult:
        pass
