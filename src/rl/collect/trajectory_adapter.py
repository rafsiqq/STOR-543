# builtin
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

# external

# internal
from src.rl.experience import StepRecord


Transition = TypeVar("Transition")


class TrajectoryAdapter(ABC, Generic[Transition]):
    @abstractmethod
    def adapt_records(self, records: list[StepRecord]) -> list[Transition]:
        pass
