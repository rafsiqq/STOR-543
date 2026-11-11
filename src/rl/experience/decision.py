# builtin
from dataclasses import dataclass

# external

# internal
from src.rl.elements import Action


@dataclass(frozen=True)
class Decision:
    action_taken: Action


@dataclass(frozen=True)
class ModelDecision(Decision):
    log_probability: float
    value: float | None = None
