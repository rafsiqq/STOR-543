# builtin
import argparse
from collections import defaultdict
import json
from math import isfinite, sqrt
from pathlib import Path
from random import Random
from time import perf_counter

# external
import numpy as np
import torch

# internal
from src.game.environment import GameEnvironment
from src.game.models import GameObservationEncoder, build_checkpoint_model


def summary(values) -> dict:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = values[np.isfinite(values)]
    result = {"count": int(values.size), "nonfinite": int(values.size - finite.size)}
    if finite.size:
        width = max(1, finite.size // 10)
        result.update(min=float(finite.min()), max=float(finite.max()), max_abs=float(np.abs(finite).max()),
                      mean=float(finite.mean()), median=float(np.median(finite)),
                      first_10pct_abs_mean=float(np.abs(finite[:width]).mean()),
                      last_10pct_abs_mean=float(np.abs(finite[-width:]).mean()))
    return result


def json_safe(value):
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(child) for child in value]
    return value


def scan_state(value, path="state", result=None) -> dict:
    if result is None:
        result = {"floating_tensors": 0, "floating_elements": 0, "nonfinite": [], "max_abs": 0.0}
    if isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex()):
        result["floating_tensors"] += 1
        result["floating_elements"] += value.numel()
        finite = torch.isfinite(value)
        count = int((~finite).sum())
        if count:
            result["nonfinite"].append({"path": path, "count": count})
        if finite.any():
            result["max_abs"] = max(result["max_abs"], float(value[finite].abs().max()))
    elif isinstance(value, float):
        if not isfinite(value):
            result["nonfinite"].append({"path": path, "count": 1})
    elif isinstance(value, dict):
        for key, child in value.items():
            scan_state(child, f"{path}.{key}", result)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            scan_state(child, f"{path}[{index}]", result)
    return result


def parameter_summary(state: dict) -> dict:
    layers = {}
    square_sum = 0.0
    elements = 0
    for name, tensor in state.items():
        if not tensor.is_floating_point():
            continue
        values = tensor.detach().double()
        if not torch.isfinite(values).all():
            continue
        squares = float(values.square().sum())
        layers[name] = {"rms": sqrt(squares / max(1, values.numel())), "max_abs": float(values.abs().max())}
        square_sum += squares
        elements += values.numel()
    return {"elements": elements, "rms": sqrt(square_sum / max(1, elements)),
            "max_abs": max((layer["max_abs"] for layer in layers.values()), default=0.0), "layers": layers}


def fixed_observations() -> torch.Tensor:
    random = Random(543)
    environment = GameEnvironment()
    states = []
    for _ in range(12):
        environment.reset()
        for move in range(121):
            state = environment.get_current_state()
            if state.is_terminal():
                break
            if move in (0, 1, 5, 15, 30, 60, 90, 120):
                states.append(state)
            environment.step(random.choice(state.get_valid_actions()))
    encoder = GameObservationEncoder()
    return torch.cat((encoder.encode_batch(states), encoder.encode_batch(
        states, player_indices=[3 - state.get_player_index() for state in states],
    )))


def probe(model, observations: torch.Tensor) -> dict:
    result = {"positions": len(observations), "nonfinite": []}
    cells = (observations.shape[1] - 2) // 2
    legal = (observations[:, :cells] + observations[:, cells:2 * cells]) == 0
    with torch.inference_mode():
        prediction = model(observations)
        for name in ("policy_logits", "values", "action_values"):
            values = getattr(prediction, name)
            if values is None:
                continue
            stats = summary(values.numpy())
            result[name] = stats
            if stats["nonfinite"]:
                result["nonfinite"].append(name)
        if prediction.policy_logits is not None and not result["nonfinite"]:
            probabilities = prediction.policy_logits.masked_fill(~legal, -torch.inf).softmax(dim=1)
            entropy = -(probabilities * probabilities.clamp_min(1e-30).log()).sum(dim=1)
            result["policy_entropy"] = summary(entropy.numpy())
            result["policy_max_probability"] = summary(probabilities.max(dim=1).values.numpy())
    return result


def audit(path: Path, observations: torch.Tensor, *, trusted: bool = False) -> dict:
    saved = torch.load(path, weights_only=not trusted, map_location="cpu", mmap=True)
    metadata = saved["metadata"]
    learner = saved["learner"]
    counters = saved.get("counters", saved)
    result = {"path": path.as_posix(), "run": path.parent.parent.as_posix(),
              "algorithm": metadata["algorithm"], "family": metadata["model_spec"]["family"],
              "opponent": metadata.get("opponent_mode"), "metadata": metadata,
              "episodes": counters["completed_episodes"], "updates": counters.get("learner_updates", learner.get("updates")),
              "max_grad_norm": learner.get("max_grad_norm"),
              "state": scan_state({key: value for key, value in saved.items() if key != "logs"}),
              "parameters": parameter_summary(learner["model"]), "metrics": {}, "issues": []}
    for name, rows in saved.get("logs", {}).get("data", {}).items():
        stats = summary([row[-1] for row in rows])
        if "gradient_norm" in name and stats["count"] and learner.get("max_grad_norm") is not None:
            clipped = [abs(row[-1]) > learner["max_grad_norm"] for row in rows]
            width = max(1, len(clipped) // 10)
            stats["fraction_above_clip"] = float(np.mean(clipped))
            stats["last_10pct_fraction_above_clip"] = float(np.mean(clipped[-width:]))
        result["metrics"][name] = stats
        if stats["nonfinite"]:
            result["issues"].append(f"Non-finite logged metric: {name}")
    if result["state"]["nonfinite"]:
        result["issues"].append("Non-finite saved numerical state")
    if result["episodes"] != int(path.stem.split("_")[-1]):
        result["issues"].append("Episode count does not match snapshot filename")
    model = build_checkpoint_model(metadata["model_spec"], algorithm=metadata["algorithm"])
    model.load_state_dict(learner["model"], strict=True)
    model.eval()
    result["probe"] = probe(model, observations)
    if result["probe"]["nonfinite"]:
        result["issues"].append("Non-finite model outputs on fixed legal positions")
    storage = learner.get("replay", {}).get("storage")
    if storage is not None and len(storage["observation"]):
        inputs = storage["observation"]
        indices = torch.linspace(0, len(inputs) - 1, min(128, len(inputs))).long()
        result["replay_probe"] = probe(model, inputs[indices])
        if result["replay_probe"]["nonfinite"]:
            result["issues"].append("Non-finite outputs on sampled saved replay observations")
    if "target_model" in learner:
        model.load_state_dict(learner["target_model"], strict=True)
        result["target_probe"] = probe(model, observations)
        if result["target_probe"]["nonfinite"]:
            result["issues"].append("Non-finite target-network outputs")
    return result


def markdown(results: list[dict]) -> str:
    groups = defaultdict(list)
    for result in results:
        groups[result["run"]].append(result)
    failures = [result for result in results if result["issues"]]
    lines = ["# Checkpoint numerical stability audit", "",
             f"Audited {len(results)} milestone checkpoints across {len(groups)} runs. "
             f"{len(failures)} checkpoints have numerical or integrity findings.", "",
             "Checks use only checkpoint contents: floating tensors/scalars in saved state, cumulative embedded metric histories, "
             "strict model loading, and forward inference on a fixed seeded set of legal game positions from both player perspectives. "
             "DQN also probes its target network and up to 128 saved replay observations. "
             "No optimizer updates or external training logs are used.", "",
             "All ranges below compare game 1,000 with game 3,000. Loss windows are the first and last 10% of "
             "logged records in the final checkpoint. Gradient norms are before clipping; some methods log averages "
             "over minibatches, so the fraction above the clipping threshold is a fraction of logged records, not "
             "necessarily the exact fraction of optimizer steps clipped. "
             "Large finite values, frequent clipping, and low policy entropy warrant review but do not alone prove divergence. "
             "Finite checkpoints and histories cannot certify convergence or playing strength, or reveal unlogged intermediate states.", "",
             "| Run | Saved state / metrics / probes | Weight RMS 1000 → 3000 | Loss early → late | Max pre-clip gradient | Final Q/value max abs | Final logit max abs |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, group in sorted(groups.items()):
        group.sort(key=lambda item: item["episodes"])
        first, last = group[0], group[-1]
        if "error" in last:
            lines.append(f"| {name} | ERROR: {last['error']} | — | — | — | — | — |")
            continue
        metrics = last["metrics"]
        loss = metrics.get("loss", metrics.get("train/loss", {}))
        gradient = metrics.get("gradient_norm", metrics.get("train/gradient_norm", {}))
        outputs = last["probe"]
        magnitude = max((stats["max_abs"] for key, stats in outputs.items()
                         if key in ("values", "action_values") and "max_abs" in stats), default=0)
        logits = outputs.get("policy_logits", {}).get("max_abs")
        logit_text = "—" if logits is None else f"{logits:.3g}"
        status = "finite" if not any(item["issues"] for item in group) else "REVIEW"
        lines.append(f"| {name.removeprefix('runs/')} | {status} | "
                     f"{first.get('parameters', {}).get('rms', 0):.3g} → {last['parameters']['rms']:.3g} | "
                     f"{loss.get('first_10pct_abs_mean', 0):.3g} → {loss.get('last_10pct_abs_mean', 0):.3g} | "
                     f"{gradient.get('max_abs', 0):.3g} | {magnitude:.3g} | {logit_text} |")
    lines += ["", "Detailed per-checkpoint, per-layer, per-metric and probe statistics are in `details.json`. "
              "Probe magnitudes are computed over the fixed legal-position set; raw logits are unbounded "
              "and should not be interpreted as rewards. Tactical difficulty schedules make loss curves nonstationary.", "",
              "## Review indicators", ""]
    for name, group in sorted(groups.items()):
        last = max(group, key=lambda item: item["episodes"])
        if "error" in last:
            continue
        loss = last["metrics"].get("loss", last["metrics"].get("train/loss", {}))
        early, late = loss.get("first_10pct_abs_mean", 0), loss.get("last_10pct_abs_mean", 0)
        if early > 0 and late / early >= 3:
            lines += [f"- {name}: late absolute mean loss is {late / early:.2f}× the early mean "
                      f"({early:.4g} → {late:.4g}). This is a learning-dynamics review flag, not a non-finite failure."]
        entropy = last["probe"].get("policy_entropy", {}).get("mean")
        probability = last["probe"].get("policy_max_probability", {}).get("mean")
        if entropy is not None and entropy < 0.3 and probability > 0.9:
            lines += [f"- {name}: concentrated policy on the probe positions (mean entropy {entropy:.3g} nats; "
                      f"mean top-action probability {probability:.1%}). Check playing strength before deciding "
                      "whether this is useful confidence or policy collapse."]
    lines += ["", "The review thresholds above (3× late/early loss and entropy below 0.3 nats with mean top-action "
              "probability above 90%) are descriptive heuristics, not statistical tests or universal divergence criteria.", ""]
    for result in failures:
        lines += [f"- {result['path']}: {'; '.join(result['issues'])}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Audit numerical state and embedded histories in milestone checkpoints")
    parser.add_argument("root", type=Path, nargs="?", default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("reports/checkpoint_stability"))
    parser.add_argument("--trusted", action="store_true", help="Use faster pickle loading only for checkpoints you created and trust")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    paths = sorted(args.root.glob("*/*/*/checkpoints/episode_*.pt"))
    if not paths:
        parser.error("No milestone checkpoints found under <root>/<method>/<backbone>/<opponent>/checkpoints")
    observations = fixed_observations()
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for index, path in enumerate(paths, 1):
        print(f"[{index}/{len(paths)}] {path}", flush=True)
        started = perf_counter()
        try:
            result = audit(path, observations, trusted=args.trusted)
        except Exception as error:
            result = {"path": path.as_posix(), "run": path.parent.parent.as_posix(),
                      "episodes": int(path.stem.split("_")[-1]), "error": str(error),
                      "issues": [f"Audit failed: {type(error).__name__}: {error}"]}
        results.append(result)
        (args.output / "details.json").write_text(json.dumps(json_safe(results), indent=2, allow_nan=False), encoding="utf-8")
        print(f"  {'REVIEW: ' + '; '.join(result['issues']) if result['issues'] else 'finite'} ({perf_counter() - started:.1f}s)", flush=True)
    (args.output / "report.md").write_text(markdown(results), encoding="utf-8")
    print(f"Report: {args.output / 'report.md'}", flush=True)
    return int(any(result["issues"] for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
