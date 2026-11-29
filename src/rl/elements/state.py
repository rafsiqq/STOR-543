# builtin
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

# external

# internal
from src.rl.elements.action import Action


T = TypeVar('T')

class State(ABC, Generic[T]):
    
    def __init__(self):
        self._terminal: bool = False
        self._representation: T | None = None
        self._set_state_representation()
        
    def is_terminal(self) -> bool:
        return self._terminal
    
    def get_representation(self) -> T:
        if self._representation is None:
            raise RuntimeError("Tried to access state with no representation")
        
        return self._representation
    
    @abstractmethod
    def get_state_key(self) -> str:
        pass
    
    @abstractmethod
    def get_valid_actions(self) -> list[Action]:
        pass
    
    @abstractmethod
    def _set_state_representation(self):
        pass    
    
    