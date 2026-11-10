# builtin
from abc import abstractmethod

# external
import numpy as np

# internal
from src.rl.elements import State, Action
from src.rl.agent.policies.policy import Policy


class ParametrizedPolicy(Policy):
    
    @abstractmethod
    def update(self, update: np.ndarray):
        pass
    
    @abstractmethod
    def get_eligibility(self, state: State, action: Action) -> np.ndarray:
        pass