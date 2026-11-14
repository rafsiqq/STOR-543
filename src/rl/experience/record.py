# builtin
from dataclasses import dataclass

# external

# internal
from src.rl.elements import State
from src.rl.experience.decision import Decision
from src.rl.environment import StepResult

@dataclass(frozen=True)
class StepRecord:
    state: State
    decision: Decision
    result: StepResult

