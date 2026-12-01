# builtin
from pathlib import Path
from pickle import UnpicklingError
from shutil import copyfile

# external
import torch

# internal


CHECKPOINT_VERSION = 1


def validate_milestones(episodes, *, total: int | None = None) -> tuple[int, ...]:
    if not isinstance(episodes, (list, tuple)) or any(type(n) is not int or n < 1 for n in episodes):
        raise ValueError("checkpoint_episodes must be positive integer episode counts")
    if list(episodes) != sorted(set(episodes)):
        raise ValueError("checkpoint_episodes must be strictly increasing and unique")
    if total is not None and episodes and episodes[-1] > total:
        raise ValueError("checkpoint_episodes must not exceed num_episodes")
    return tuple(episodes)


def save_checkpoint(checkpoint: dict, path: Path, *, episode: int, milestones: tuple[int, ...]):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    if episode in milestones:
        snapshot = path.parent / "checkpoints" / f"episode_{episode}.pt"
        if not snapshot.exists():
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            temporary = snapshot.with_suffix(".pt.tmp")
            copyfile(path, temporary)
            temporary.replace(snapshot)


def load_checkpoint(path: str | Path) -> dict:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError(f"Invalid Torch checkpoint: {path}") from error
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported checkpoint format; legacy NumPy weights require a fresh run")
    return checkpoint
