# builtin
from abc import ABC, abstractmethod

# external

# internal
from src.rl.agent.selection import ActMode
from src.rl.elements import State
from src.rl.experience import Decision


class Agent(ABC):
    @abstractmethod
    def act(self, state: State, *, mode: ActMode = "collect") -> Decision:
        pass
