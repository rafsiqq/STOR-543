# builtin
from dataclasses import dataclass

# external

# internal
from src.rl.elements import State, Reward

@dataclass(frozen=True)
class StepResult:
    next_state: State
    reward: Reward
    terminated: bool
    truncated: bool