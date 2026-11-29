# builtin
from collections.abc import Iterable
from copy import deepcopy
from random import Random
from typing import Any, Generic, TypeVar

# external

# internal


Sample = TypeVar("Sample")


class SampleReplayBuffer(Generic[Sample]):
    def __init__(self, capacity: int, *, min_size: int = 1, seed: int | None = None):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Replay capacity must be a positive integer")
        if type(min_size) is not int or not 1 <= min_size <= capacity:
            raise ValueError("Replay minimum size must be between one and capacity")
        if seed is not None and type(seed) is not int:
            raise ValueError("Replay seed must be an integer or None")
        self.capacity = capacity
        self.min_size = min_size
        self._items: list[Sample] = []
        self._next_index = 0
        self._rng = Random(seed)

    def __len__(self) -> int:
        return len(self._items)

    def add(self, sample: Sample):
        item = self._copy_item(sample)
        if len(self) < self.capacity:
            self._items.append(item)
        else:
            self._items[self._next_index] = item
        self._next_index = (self._next_index + 1) % self.capacity

    def extend(self, samples: Iterable[Sample]):
        for sample in samples:
            self.add(sample)

    def can_sample(self, batch_size: int) -> bool:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Replay batch size must be a positive integer")
        return len(self) >= max(batch_size, self.min_size)

    def sample(self, batch_size: int) -> list[Sample]:
        if not self.can_sample(batch_size):
            raise ValueError("Replay has insufficient samples for the batch or minimum size")
        indices = self._rng.sample(range(len(self)), batch_size)
        return [self._copy_item(self._items[index]) for index in indices]

    def _copy_item(self, sample: Sample) -> Sample:
        return deepcopy(sample)

    def _serialize(self, sample: Sample) -> Any:
        return self._copy_item(sample)

    def _deserialize(self, item: Any) -> Sample:
        return self._copy_item(item)

    def state_dict(self) -> dict[str, Any]:
        return {
            "format_version": 1,
            "capacity": self.capacity,
            "min_size": self.min_size,
            "items": [self._serialize(item) for item in self._items],
            "next_index": self._next_index,
            "rng_state": self._rng.getstate(),
        }

    def load_state_dict(self, state: dict[str, Any]):
        if state.get("format_version") != 1:
            raise ValueError("Unsupported replay checkpoint format")
        if state["capacity"] != self.capacity or state["min_size"] != self.min_size:
            raise ValueError("Replay checkpoint capacity and minimum size must match")
        items = [self._deserialize(item) for item in state["items"]]
        index = state["next_index"]
        if len(items) > self.capacity or type(index) is not int or not 0 <= index < self.capacity:
            raise ValueError("Invalid replay checkpoint contents")
        if len(items) < self.capacity and index != len(items):
            raise ValueError("Invalid replay checkpoint insertion index")
        rng = Random()
        rng.setstate(state["rng_state"])
        self._items = items
        self._next_index = index
        self._rng = rng
