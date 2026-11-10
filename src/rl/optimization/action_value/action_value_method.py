# builtin
from abc import abstractmethod

# external

# internal
from src.rl.agent import ActionValueFunction, ActionValuePolicy
from src.rl.optimization.optimization_method import OptimizationMethod

class ActionValueMethod(OptimizationMethod):
    def __init__(self, discount: float, step_size: float):
        super().__init__(discount)
        self._step_size: float = step_size
        
    @property
    def step_size(self) -> float:
        return self._step_size
    
    @property
    @abstractmethod
    def policy(self) -> ActionValuePolicy:
        pass    
    
    @property
    @abstractmethod
    def q_function(self) -> ActionValueFunction:
        pass