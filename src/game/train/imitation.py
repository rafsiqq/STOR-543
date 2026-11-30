# builtin
from pathlib import Path

# external
import torch
from torch import Tensor, nn

# internal
from src.game.models import build_model
from src.game.models.specification import required_roles
from src.game.train.imitation_data import imitation_data, tactical_examples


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
    model: str | None = None,
    dataset_path: str | Path | None = None,
) -> list[dict[str, float]]:
    if set(required_roles(algorithm)) != {"policy", "value"}:
        raise ValueError("Pretraining requires policy and value roles")
    for name, count in {"epochs": epochs, "batch_size": batch_size, "games": games, "validation_games": validation_games}.items():
        if type(count) is not int or count < 1:
            raise ValueError(f"{name} must be a positive integer")
    destination = Path(save_path)
    if destination.exists():
        raise ValueError("Pretrained model already exists; choose a new save_path")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = build_model(algorithm, model, device=device, **(model_kwargs or {}))
    data = imitation_data(dataset_path, games=games, validation_games=validation_games,
                          max_noise=max_noise, random_opening_stones=random_opening_stones, seed=seed)
    train = [tensor.to(device) for tensor in data["train"]]
    validation = [tensor.to(device) for tensor in data["validation"]]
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
        "model_spec": model.spec,
        "model": model.state_dict(),
        "history": history,
        "dataset": {"identity": data["identity"], "generation": data["generation"]},
        "pretraining": {"epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
                        "value_loss_weight": value_loss_weight, "seed": seed, "optimizer": "Adam"},
    }, destination)
    return history
