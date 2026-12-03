# builtin
import argparse
import math
from pathlib import Path
import signal
import time

# external
import torch
import yaml

# internal
from src.game.models import build_model
from src.game.train.foresight_data import CELLS, SIZE, generate


def board_symmetries() -> torch.Tensor:
    grid = torch.arange(CELLS).reshape(SIZE, SIZE)
    views = [torch.rot90(flipped, turns) for flipped in (grid, grid.flip(1)) for turns in range(4)]
    return torch.stack([view.reshape(-1) for view in views])


def losses(model, observations, targets, weights, outcomes):
    prediction = model(observations)
    legal = observations[:, :CELLS] + observations[:, CELLS:2 * CELLS] == 0
    logits = prediction.policy_logits.masked_fill(~legal, -torch.inf)
    policy = -(targets * logits.log_softmax(dim=-1).masked_fill(~legal, 0.0)).sum(dim=-1)
    value = (prediction.values - outcomes) ** 2
    hit = targets.gather(1, logits.argmax(dim=-1, keepdim=True)).gt(0).float().squeeze(1)
    return (policy * weights).sum() / weights.sum(), value.mean(), hit, weights > 1


def load(directory: Path, device: str):
    shards = [torch.load(path) for path in sorted(directory.glob("shard_*.pt"))]
    return [torch.cat([shard[name] for shard in shards]).to(device) for name in ("observations", "targets", "weights", "outcomes")]


def batch_of(data, rows, symmetry=None):
    observations, targets, weights, outcomes = (tensor[rows] for tensor in data)
    if symmetry is not None:
        observations = torch.cat((observations[:, :CELLS][:, symmetry], observations[:, CELLS:2 * CELLS][:, symmetry], observations[:, 2 * CELLS:]), dim=1)
        targets = targets[:, symmetry]
    targets = targets.float()
    return observations.float(), targets / targets.sum(dim=1, keepdim=True), weights, outcomes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pretrain a PPO model on the foresight tactical player; stop with SIGTERM and rerun to resume")
    parser.add_argument("config", type=Path)
    config = yaml.safe_load(parser.parse_args(argv).config.read_text())
    run = Path(config["run_dir"])
    run.mkdir(parents=True, exist_ok=True)
    data_dir = Path(config["data_dir"])
    generate(data_dir, config["shards"], config["games_per_shard"], config["workers"])
    device = config["device"]
    data = load(data_dir, device)
    held_out = torch.load(data_dir / "shard_000.pt")["weights"].shape[0]
    count = data[0].shape[0]
    torch.manual_seed(config["seed"])
    model = build_model("ppo", None, device=device, **config["model_kwargs"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=1e-4)
    steps_per_epoch = (count - held_out) // config["batch_size"]
    total = steps_per_epoch * config["epochs"]
    state_path = run / "state.pt"
    step, history = 0, []
    if state_path.exists():
        state = torch.load(state_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, history = state["step"], state["history"]
        print(f"resumed at step {step}/{total}", flush=True)
    symmetries = board_symmetries().to(device)
    stop = {"requested": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(requested=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(requested=True))

    def save() -> None:
        temporary = state_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "history": history}, temporary)
        temporary.replace(state_path)

    def validate() -> dict:
        model.eval()
        hits, urgent = [], []
        with torch.no_grad():
            for rows in torch.arange(held_out, device=device).split(2048):
                _, _, hit, flagged = losses(model, *batch_of(data, rows))
                hits.append(hit)
                urgent.append(flagged)
        model.train()
        hits, urgent = torch.cat(hits), torch.cat(urgent)
        return {"step": step, "accuracy": hits.mean().item(), "urgent_accuracy": hits[urgent].mean().item()}

    model.train()
    started = time.time()
    while step < total and not stop["requested"]:
        for group in optimizer.param_groups:
            group["lr"] = config["learning_rate"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / total)))
        generator = torch.Generator().manual_seed(config["seed"] * 1_000_003 + step)
        rows = (torch.randint(held_out, count, (config["batch_size"],), generator=generator)).to(device)
        symmetry = symmetries[int(torch.randint(8, (1,), generator=generator))]
        policy, value, _, _ = losses(model, *batch_of(data, rows, symmetry))
        optimizer.zero_grad()
        (policy + config["value_loss_weight"] * value).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        if step % 100 == 0:
            print(f"step {step}/{total} policy_loss={policy.item():.3f} value_loss={value.item():.3f} "
                  f"{(time.time() - started):.0f}s", flush=True)
        if step % config["save_every"] == 0 or step == total:
            history.append(validate())
            print(f"validation {history[-1]}", flush=True)
            save()
    save()
    if step < total:
        print(f"stopped at step {step}/{total}; run again to resume", flush=True)
        return
    cpu_model = {name: tensor.cpu() for name, tensor in model.state_dict().items()}
    Path(config["save_path"]).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"algorithm": "ppo", "model_spec": model.spec, "model": cpu_model, "history": history}, config["save_path"])
    print(f"finished; saved {config['save_path']}", flush=True)


if __name__ == "__main__":
    main()
