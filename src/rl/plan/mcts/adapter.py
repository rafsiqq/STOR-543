# builtin
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

# external

# internal
from src.rl.elements import Reward, State, Action


@dataclass
class LeafEvaluation:
    value: float
    priors: dict[Action, float]


class MCTSAdapter(ABC):
    
    def get_selection_sign(self, state: State) -> Literal[1, -1]:
        return 1
    
    @abstractmethod
    def evaluate(self, state: State) -> LeafEvaluation:
        pass
    
    @abstractmethod
    def process_reward(self, reward: Reward) -> float:
        pass