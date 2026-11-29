# builtin
from math import isfinite
from typing import Any

# external
import torch
from torch import Tensor

# internal
from src.rl.experience.transition import LearningTransition


_TENSOR_FIELDS = (
    "observation",
    "next_observation",
    "action_index",
    "reward",
    "terminated",
    "truncated",
    "decision_steps",
    "legal_mask",
    "next_legal_mask",
)


class ReplayBuffer:
    def __init__(self, capacity: int):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Replay capacity must be a positive integer")
        self._capacity = capacity
        self._size = 0
        self._position = 0
        self._storage: dict[str, Tensor] | None = None

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return self._size

    def add(self, transition: LearningTransition):
        observation = self._observation(transition.observation, "observation")
        next_observation = self._observation(transition.next_observation, "next_observation")
        if observation.shape != next_observation.shape or observation.dtype != next_observation.dtype:
            raise ValueError("Replay observations must have matching shapes and dtypes")
        legal_mask = self._mask(transition.legal_mask, "legal_mask")
        action_index = transition.action_index
        if type(action_index) is not int or not 0 <= action_index < legal_mask.numel():
            raise ValueError("Replay action index is out of bounds")
        if not legal_mask[action_index].item():
            raise ValueError("Replay action must be legal")
        next_legal_mask = transition.next_legal_mask
        if next_legal_mask is None:
            next_legal_mask = torch.zeros_like(legal_mask)
        else:
            next_legal_mask = self._mask(next_legal_mask, "next_legal_mask")
            if next_legal_mask.shape != legal_mask.shape:
                raise ValueError("Current and next legal masks must have matching shapes")
        if type(transition.terminated) is not bool or type(transition.truncated) is not bool:
            raise ValueError("Replay termination flags must be booleans")
        if type(transition.decision_steps) is not int or transition.decision_steps < 1:
            raise ValueError("Replay decision_steps must be a positive integer")
        if not isfinite(transition.reward):
            raise ValueError("Replay reward must be finite")

        if self._storage is None:
            self._allocate(observation, legal_mask)
        elif (
            self._storage["observation"].shape[1:] != observation.shape
            or self._storage["observation"].dtype != observation.dtype
            or self._storage["legal_mask"].shape[1:] != legal_mask.shape
        ):
            raise ValueError("Replay transition shape or dtype does not match stored entries")

        values = {
            "observation": observation,
            "next_observation": next_observation,
            "action_index": torch.tensor(action_index, dtype=torch.int64),
            "reward": torch.tensor(transition.reward, dtype=torch.float32),
            "terminated": torch.tensor(transition.terminated, dtype=torch.bool),
            "truncated": torch.tensor(transition.truncated, dtype=torch.bool),
            "decision_steps": torch.tensor(transition.decision_steps, dtype=torch.int64),
            "legal_mask": legal_mask,
            "next_legal_mask": next_legal_mask,
        }
        for field, value in values.items():
            self._storage[field][self._position].copy_(value.to(device="cpu"))
        self._position = (self._position + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def sample(self, batch_size: int, generator: torch.Generator) -> dict[str, Tensor]:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Batch size must be a positive integer")
        if batch_size > self._size:
            raise ValueError("Replay buffer does not contain enough samples")
        if generator.device.type != "cpu":
            raise ValueError("Replay sampling requires a CPU generator")
        indices = torch.randperm(self._size, generator=generator)[:batch_size]
        if self._storage is None:
            raise RuntimeError("Replay buffer storage has not been initialized")
        return {field: values.index_select(0, indices) for field, values in self._storage.items()}

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self._capacity,
            "size": self._size,
            "position": self._position,
            "storage": None if self._storage is None else {
                field: values[:self._size].detach().clone()
                for field, values in self._storage.items()
            },
        }

    def load_state_dict(self, state: dict[str, Any]):
        if type(state.get("capacity")) is not int or state["capacity"] != self._capacity:
            raise ValueError("Replay checkpoint capacity does not match")
        size = state.get("size")
        position = state.get("position")
        if type(size) is not int or not 0 <= size <= self._capacity:
            raise ValueError("Invalid replay checkpoint size")
        if type(position) is not int or not 0 <= position < self._capacity:
            raise ValueError("Invalid replay checkpoint position")
        storage = state.get("storage")
        if size == 0:
            if storage is not None or position != 0:
                raise ValueError("Invalid empty replay checkpoint")
            self._size = 0
            self._position = 0
            self._storage = None
            return
        if not isinstance(storage, dict) or set(storage) != set(_TENSOR_FIELDS):
            raise ValueError("Invalid replay checkpoint fields")
        if size < self._capacity and position != size:
            raise ValueError("Invalid partially filled replay checkpoint position")
        if size == self._capacity and position >= self._capacity:
            raise ValueError("Invalid full replay checkpoint position")
        tensors = {}
        for field in _TENSOR_FIELDS:
            value = storage[field]
            if not isinstance(value, Tensor) or value.ndim < 1 or value.shape[0] != size:
                raise ValueError(f"Invalid replay checkpoint tensor: {field}")
            tensors[field] = value.detach().to(device="cpu").clone()
        if tensors["observation"].shape != tensors["next_observation"].shape:
            raise ValueError("Replay checkpoint observation shapes do not match")
        if tensors["legal_mask"].shape != tensors["next_legal_mask"].shape:
            raise ValueError("Replay checkpoint legal-mask shapes do not match")
        if (
            tensors["observation"].ndim != 2
            or tensors["observation"].shape[1] < 1
            or tensors["legal_mask"].ndim != 2
            or tensors["legal_mask"].shape[1] < 1
            or any(tensors[field].shape != (size,) for field in (
                "action_index", "reward", "terminated", "truncated", "decision_steps"
            ))
        ):
            raise ValueError("Invalid replay checkpoint tensor shapes")
        expected_dtypes = {
            "action_index": torch.int64,
            "reward": torch.float32,
            "terminated": torch.bool,
            "truncated": torch.bool,
            "decision_steps": torch.int64,
            "legal_mask": torch.bool,
            "next_legal_mask": torch.bool,
        }
        if not tensors["observation"].is_floating_point() or (
            tensors["next_observation"].dtype != tensors["observation"].dtype
        ):
            raise ValueError("Invalid replay checkpoint observation dtype")
        if any(tensors[field].dtype != dtype for field, dtype in expected_dtypes.items()):
            raise ValueError("Invalid replay checkpoint tensor dtype")
        if (
            not torch.isfinite(tensors["observation"]).all()
            or not torch.isfinite(tensors["next_observation"]).all()
            or not torch.isfinite(tensors["reward"]).all()
            or (tensors["decision_steps"] < 1).any()
        ):
            raise ValueError("Invalid replay checkpoint tensor values")
        actions = tensors["action_index"]
        if (actions < 0).any() or (actions >= tensors["legal_mask"].shape[1]).any():
            raise ValueError("Invalid replay checkpoint action indices")
        if not tensors["legal_mask"].gather(1, actions.unsqueeze(1)).all():
            raise ValueError("Replay checkpoint contains an illegal action")
        self._allocate(tensors["observation"][0], tensors["legal_mask"][0])
        for field in _TENSOR_FIELDS:
            self._storage[field][:size].copy_(tensors[field])
        self._size = size
        self._position = position

    def _allocate(self, observation: Tensor, legal_mask: Tensor):
        shapes = {
            "observation": observation.shape,
            "next_observation": observation.shape,
            "action_index": (),
            "reward": (),
            "terminated": (),
            "truncated": (),
            "decision_steps": (),
            "legal_mask": legal_mask.shape,
            "next_legal_mask": legal_mask.shape,
        }
        dtypes = {
            "observation": observation.dtype,
            "next_observation": observation.dtype,
            "action_index": torch.int64,
            "reward": torch.float32,
            "terminated": torch.bool,
            "truncated": torch.bool,
            "decision_steps": torch.int64,
            "legal_mask": torch.bool,
            "next_legal_mask": torch.bool,
        }
        self._storage = {
            field: torch.empty((self._capacity, *shape), dtype=dtypes[field])
            for field, shape in shapes.items()
        }

    def _observation(self, value: Tensor, name: str) -> Tensor:
        if (
            not isinstance(value, Tensor)
            or value.ndim != 2
            or value.shape[0] != 1
            or not value.is_floating_point()
            or not torch.isfinite(value).all().item()
        ):
            raise ValueError(f"{name} must be finite floating-point data shaped [1, features]")
        return value[0].detach().to(device="cpu")

    def _mask(self, value: Tensor, name: str) -> Tensor:
        if not isinstance(value, Tensor) or value.ndim != 1 or value.dtype != torch.bool:
            raise ValueError(f"{name} must be a one-dimensional boolean tensor")
        return value.detach().to(device="cpu")
