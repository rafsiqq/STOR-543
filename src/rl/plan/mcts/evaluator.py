# builtin
from abc import ABC, abstractmethod
from dataclasses import dataclass

# external

# internal
from src.rl.elements import State, Action


@dataclass
class LeafEvaluation:
    value: float
    priors: dict[Action, float]


class MCTSEvaluator(ABC):
    
    @abstractmethod
    def evaluate(self, state: State) -> LeafEvaluation:
        pass