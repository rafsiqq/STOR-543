# builtin
from pathlib import Path

# external
import numpy as np
import torch
from torch import Tensor, nn

# internal
from src.game.agent.tactical import stones_left_in_turn, tactical_scores
from src.game.elements import GameAction
from src.game.environment import GameEnvironment
from src.game.models import GameObservationEncoder, build_model, model_spec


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


def imitation_losses(model: nn.Module, observations: Tensor, targets: Tensor, outcomes: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    prediction = model(observations)
    size = targets.shape[1]
    legal = observations[:, :size] + observations[:, size:2 * size] == 0
    logits = prediction.policy_logits.masked_fill(~legal, -torch.inf)
    policy_loss = -(targets * logits.log_softmax(dim=-1).masked_fill(~legal, 0.0)).sum(dim=-1).mean()
    value_loss = ((prediction.values - outcomes) ** 2).mean()
    accuracy = targets.gather(1, logits.argmax(dim=-1, keepdim=True)).gt(0).float().mean()
    return policy_loss, value_loss, accuracy


def pretrain(
    save_path: str | Path,
    algorithm: str,
    *,
    games: int = 500,
    validation_games: int = 50,
    epochs: int = 8,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    value_loss_weight: float = 0.5,
    max_noise: float = 0.5,
    random_opening_stones: int = 0,
    seed: int = 543,
    device: str = "cpu",
    model_kwargs: dict | None = None,
) -> list[dict[str, float]]:
    destination = Path(save_path)
    if destination.exists():
        raise ValueError("Pretrained model already exists; choose a new save_path")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = build_model(algorithm, device=device, **(model_kwargs or {}))
    data_options = {"max_noise": max_noise, "random_opening_stones": random_opening_stones, "generator": generator}
    train = [tensor.to(device) for tensor in tactical_examples(games, **data_options)]
    validation = [tensor.to(device) for tensor in tactical_examples(validation_games, **data_options)]
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(train[0].shape[0], generator=generator).split(batch_size):
            policy_loss, value_loss, _ = imitation_losses(model, *(tensor[batch.to(device)] for tensor in train))
            optimizer.zero_grad()
            (policy_loss + value_loss_weight * value_loss).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            policy_loss, value_loss, accuracy = imitation_losses(model, *validation)
        history.append({
            "epoch": epoch, "examples": train[0].shape[0], "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(), "accuracy": accuracy.item(),
        })
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "algorithm": algorithm,
        "model_spec": model_spec(algorithm, **(model_kwargs or {})),
        "model": model.state_dict(),
        "history": history,
    }, destination)
    return history
