# builtin
from hashlib import sha256
import json
from pathlib import Path

# external
import numpy as np
import torch
from torch import Tensor

# internal
from src.game.agent.tactical import stones_left_in_turn, tactical_scores
from src.game.constants import MODEL_IN_DIM, POLICY_OUT_DIM
from src.game.elements import GameAction
from src.game.environment import GameEnvironment
from src.game.models import GameObservationEncoder


def tactical_examples(
    games: int,
    *,
    max_noise: float = 0.5,
    random_opening_stones: int = 0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    if type(games) is not int or games < 1:
        raise ValueError("games must be a positive integer")
    if not 0.0 <= max_noise <= 1.0:
        raise ValueError("max_noise must lie between 0 and 1")
    environment = GameEnvironment(random_opening_stones=random_opening_stones, generator=generator)
    encoder = GameObservationEncoder()
    states, targets, outcomes = [], [], []
    for _ in range(games):
        noise = max_noise * float(torch.rand((), generator=generator))
        environment.reset()
        players = []
        while not environment.is_episode_over():
            state = environment.get_current_state()
            player = state.get_player_index()
            scores = tactical_scores(state.board, player, stones_left_in_turn(int((state.board != 0).sum())))
            best = scores == scores.max()
            states.append(state)
            targets.append(best / best.sum())
            players.append(player)
            choices = np.flatnonzero(state.board.reshape(-1) == 0 if torch.rand((), generator=generator) < noise else best)
            choice = choices[int(torch.randint(choices.size, (1,), generator=generator))]
            environment.step(GameAction.from_flattened_index(player, int(choice)))
        winner = environment.get_current_state().get_win_index()
        outcomes += [0.0 if winner is None else 1.0 if winner == player else -1.0 for player in players]
    return (
        encoder.encode_batch(states),
        torch.tensor(np.array(targets), dtype=torch.float32),
        torch.tensor(outcomes, dtype=torch.float32),
    )


def dataset_identity(data: dict) -> str:
    digest = sha256(json.dumps(data["generation"], sort_keys=True).encode())
    for split in ("train", "validation"):
        for tensor in data[split]:
            digest.update(str((split, tuple(tensor.shape), tensor.dtype)).encode())
            digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_dataset(data: dict, generation: dict):
    if not isinstance(data, dict) or data.get("format_version") != 1 or data.get("generation") != generation:
        raise ValueError("Imitation dataset generation settings do not match")
    for split in ("train", "validation"):
        tensors = data.get(split)
        if not isinstance(tensors, (list, tuple)) or len(tensors) != 3 or any(
            not isinstance(tensor, Tensor) or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()
            for tensor in tensors
        ):
            raise ValueError("Invalid imitation dataset tensors")
        observations, targets, outcomes = tensors
        count = observations.shape[0] if observations.ndim == 2 else 0
        if count == 0 or observations.shape != (count, MODEL_IN_DIM) or targets.shape != (count, POLICY_OUT_DIM) or outcomes.shape != (count,):
            raise ValueError("Invalid imitation dataset shapes")
        occupied = observations[:, :POLICY_OUT_DIM] + observations[:, POLICY_OUT_DIM:2 * POLICY_OUT_DIM] > 0
        if (targets < 0).any() or (targets[occupied] != 0).any() or not torch.allclose(targets.sum(1), torch.ones(count)) or (outcomes.abs() > 1).any():
            raise ValueError("Invalid imitation dataset targets")
    if data.get("identity") != dataset_identity(data):
        raise ValueError("Imitation dataset identity does not match its contents")


def imitation_data(path: str | Path | None, *, games: int, validation_games: int,
                   max_noise: float, random_opening_stones: int, seed: int) -> dict:
    generation = {
        "games": games, "validation_games": validation_games, "max_noise": max_noise,
        "random_opening_stones": random_opening_stones, "seed": seed,
        "validation_seed": seed + 1, "observation": "own_opponent_next_turn_v1",
        "teacher": "tactical_scores_v1",
    }
    destination = Path(path) if path is not None else None
    if destination is not None and destination.exists():
        data = torch.load(destination, map_location="cpu", weights_only=True)
    else:
        options = {"max_noise": max_noise, "random_opening_stones": random_opening_stones}
        data = {
            "format_version": 1, "generation": generation,
            "train": tactical_examples(games, **options, generator=torch.Generator().manual_seed(seed)),
            "validation": tactical_examples(validation_games, **options, generator=torch.Generator().manual_seed(seed + 1)),
        }
        data["identity"] = dataset_identity(data)
        validate_dataset(data, generation)
        if destination is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            torch.save(data, temporary)
            temporary.replace(destination)
    validate_dataset(data, generation)
    return data


