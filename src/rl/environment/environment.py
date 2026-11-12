# builtin
from abc import ABC, abstractmethod

# external

# internal
from src.rl.elements import State, Action, Reward
from src.rl.environment.simulator import Simulator
from src.rl.environment.step_result import StepResult


class EpisodicRLEnvironment(ABC):
    def __init__(self, simulator: Simulator):
        self.simulator: Simulator = simulator
        self.current_state: State | None = None
        self.truncated: bool = False        
    
    def is_episode_over(self) -> bool:
        if self.current_state is None: 
            return False
        
        return self.current_state.is_terminal() or self.truncated
    
    @abstractmethod
    def reset(self) -> State:
        pass
    
    def step(self, action: Action) -> StepResult:
        if self.current_state is None:
            raise RuntimeError("Cannot step environment when current state is None")
        
        if self.is_episode_over():
            raise ValueError("Cannot take an action after the game has ended")

        result = self.simulator.transition(self.current_state, action)
        self.current_state = result.next_state
        self.truncated = result.truncated
        
        return result
    
    def get_current_state(self) -> State:
        if self.current_state is None:
            raise RuntimeError("Cannot get current state prior to resetting environment")
        
        return self.current_state
