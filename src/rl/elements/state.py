# builtin
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

# external
from pydantic import BaseModel

# internal
from src.rl.elements.action import Action


T = TypeVar('T')

class State(ABC, BaseModel, Generic[T]):
    terminal: bool = False
    _representation: T | None = None
    
    def model_post_init(self, context):
        self._post_init(context)
        self._set_state_representation()
    
    def get_representation(self) -> T:
        if self._representation is None:
            raise RuntimeError("Tried to access state with no representation")
        
        return self._representation
    
    def _post_init(self, context: Any):
        pass
    
    @abstractmethod
    def _set_state_representation(self):
        pass    
    
    @abstractmethod
    def get_valid_actions(self) -> list[Action]:
        pass
    