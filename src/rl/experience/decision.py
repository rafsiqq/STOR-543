# builtin
from dataclasses import dataclass

# external

# internal
from src.rl.elements import Action

@dataclass(frozen=True)
class Decision:
    action_taken: Action 