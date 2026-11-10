# builtin
from abc import ABC, abstractmethod

# external

# internal
from src.rl.elements import State, Action


class EpisodicRLEnvironment(ABC):
    def __init__(self):
        self.history: list[State] = []
        self.current_state: State | None = None
        
        self._setup_reward_signal()
    
    def is_episode_over(self) -> bool:
        if self.current_state is None: 
            return False
        
        return self.current_state.is_terminal()
    
    @abstractmethod
    def _setup_reward_signal(self):
        pass
    
    @abstractmethod
    def reset(self) -> State:
        pass
    
    @abstractmethod
    def step(self, action: Action) -> tuple[State, float]:
        pass