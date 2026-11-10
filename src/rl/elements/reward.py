# builtin
from abc import ABC, abstractmethod

# external

# internal
from src.rl.elements.state import State
from src.rl.elements.action import Action


class RewardSignal(ABC):

    @abstractmethod
    def get_reward(self, old_state: State, new_state: State, action: Action) -> float:
        pass