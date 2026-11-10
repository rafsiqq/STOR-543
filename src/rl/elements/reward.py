# builtin
from abc import ABC, abstractmethod

# external

# internal
from src.rl.elements.state import State, Action


class Reward(ABC):
    
    @abstractmethod
    def get_reward_from(self, state: State, action: Action) -> float:
        pass