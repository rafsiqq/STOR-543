# builtin
from pathlib import Path
from pickle import UnpicklingError

# external
import torch

# internal


CHECKPOINT_VERSION = 1


def load_checkpoint(path: str | Path) -> dict:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError(f"Invalid Torch checkpoint: {path}") from error
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported checkpoint format; legacy NumPy weights require a fresh run")
    return checkpoint
