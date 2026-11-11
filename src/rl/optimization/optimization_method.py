# builtin
from abc import ABC, abstractmethod

# external

# internal
from src.rl.elements.reward import Reward
from src.rl.elements import State, Action
from src.rl.agent import Policy


class OptimizationMethod(ABC):
    def __init__(self, discount: float):
        self._discount: float = discount
    
    @property
    def discount(self) -> float:
        return self._discount
    
    @property
    @abstractmethod
    def policy(self) -> Policy:
        pass
    
    @abstractmethod
    def reset(self):
        pass
    
    @abstractmethod
    def improve(self, state: State, action: Action, reward: Reward, next_state: State, next_action: Action | None = None) -> dict:
        pass
