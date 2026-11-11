# builtin
from abc import ABC, abstractmethod

# external

# internal
from src.rl.elements import State, Action
from src.rl.environment.step_result import StepResult


class Simulator(ABC):
    
    @abstractmethod
    def transition(self, state: State, action: Action) -> StepResult:
        pass