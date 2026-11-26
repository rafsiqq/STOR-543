# builtin
from abc import ABC, abstractmethod
from dataclasses import dataclass

# external

# internal
from src.rl.elements import Action, State


@dataclass
class SearchResult:
    starting_state: State
    chosen_action: Action
    

class Search(ABC):
    
    @abstractmethod
    def search(self, current_state: State) -> SearchResult:
        pass