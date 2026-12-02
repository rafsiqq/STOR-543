# builtin
import argparse
from itertools import product
import json
from pathlib import Path

# external
import torch
from tqdm.auto import tqdm

# internal
from scripts.evaluate import load_evaluation_agent, play_games


MODELS = ("sarsa", "double_dqn", "ppo", "klent", "alphazero")
BACKBONES = ("feedforward", "resnet")
TRAINING_OPPONENTS = ("self_play", "tactical")
STAGES = (1000, 2000, 3000)
TACTICAL_PERCENTAGES = (0, 20, 40, 60, 80, 100)


def checkpoint_grid(runs_dir, models, backbones, training_opponents, stages):
    checkpoints = []
    for model, backbone, training_opponent, stage in product(models, backbones, training_opponents, stages):
        path = Path(runs_dir) / model / backbone / training_opponent / "checkpoints" / f"episode_{stage}.pt"
        checkpoints.append((model, backbone, training_opponent, stage, path))
    missing = [str(row[-1]) for row in checkpoints if not row[-1].is_file()]
    if missing:
        raise ValueError("Missing milestone checkpoints:\n" + "\n".join(missing))
    return checkpoints


def write_report(report: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)


def evaluate_sweep(
    runs_dir: str | Path = "runs",
    output: str | Path = "reports/evaluation/win_rates.json",
    *,
    games: int = 100,
    seed: int = 543,
    models=MODELS,
    backbones=BACKBONES,
    training_opponents=TRAINING_OPPONENTS,
    stages=STAGES,
) -> dict:
    if type(games) is not int or games < 2 or games % 2:
        raise ValueError("games must be a positive even integer of at least two for equal seats")
    if type(seed) is not int or not 0 <= seed < 2**63 - 1:
        raise ValueError("seed must be an integer in [0, 2**63 - 1)")
    checkpoints = checkpoint_grid(runs_dir, models, backbones, training_opponents, stages)
    if not checkpoints:
        raise ValueError("Select at least one checkpoint")
    output = Path(output)
    report = {
        "schema_version": 1,
        "games_per_matchup": games,
        "seed": seed,
        "seats": "alternating, equal games per seat, model starts first",
        "win_rate_definition": "wins / games (draws count as non-wins)",
        "tactical_percent_definition": "probability of a tactical move; remaining moves are uniform random",
        "expected_matchups": len(checkpoints) * len(TACTICAL_PERCENTAGES),
        "complete": False,
        "results": [],
    }
    with tqdm(total=report["expected_matchups"], desc="Matchups", unit="matchup") as progress:
        for model, backbone, training_opponent, stage, path in checkpoints:
            agent, metadata = load_evaluation_agent(path, seed=seed)
            expected_algorithm = "dqn" if model == "double_dqn" else model
            if (metadata["algorithm"] != expected_algorithm
                    or metadata["model_spec"]["family"] != backbone
                    or metadata.get("opponent_mode") != training_opponent):
                raise ValueError(f"Checkpoint metadata does not match its run directory: {path}")
            for percent in TACTICAL_PERCENTAGES:
                opponent = "random" if percent == 0 else "tactical"
                mistake_rate = (100 - percent) / 100
                progress.set_postfix_str(f"{model}/{backbone}/{training_opponent}/{stage}, {percent}% tactical")
                counts = play_games(agent, games=games, seed=seed, opponent=opponent, mistake_rate=mistake_rate,
                                    progress=True)
                row = {
                    "model": model,
                    "algorithm": metadata["algorithm"],
                    "backbone": backbone,
                    "training_opponent": training_opponent,
                    "checkpoint_episodes": stage,
                    "checkpoint": path.as_posix(),
                    "evaluation_method": "mcts" if model == "alphazero" else "greedy",
                    "search": metadata.get("search") if model == "alphazero" else None,
                    "evaluation_opponent": opponent,
                    "tactical_percent": percent,
                    "mistake_rate": mistake_rate,
                    "games": games,
                    "seed": seed,
                    **counts,
                    "win_rate": counts["wins"] / games,
                    "draw_rate": counts["draws"] / games,
                    "loss_rate": counts["losses"] / games,
                }
                report["results"].append(row)
                write_report(report, output)
                progress.update(1)
                tqdm.write(
                    f"[{len(report['results'])}/{report['expected_matchups']}] "
                    f"{model}/{backbone}/{training_opponent}/{stage} vs {percent}% tactical: "
                    f"win_rate={row['win_rate']:.1%} "
                    f"W/D/L={counts['wins']}/{counts['draws']}/{counts['losses']}",
                )
    report["complete"] = True
    write_report(report, output)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate milestone checkpoints against six random/tactical strengths")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("reports/evaluation/win_rates.json"))
    parser.add_argument("--games", type=int, default=100, help="Even number of games per checkpoint/opponent matchup")
    parser.add_argument("--seed", type=int, default=543)
    parser.add_argument("--threads", type=int, default=1, help="Torch CPU threads")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=BACKBONES)
    parser.add_argument("--training-opponents", nargs="+", choices=TRAINING_OPPONENTS, default=TRAINING_OPPONENTS)
    parser.add_argument("--stages", nargs="+", type=int, choices=STAGES, default=STAGES)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        evaluate_sweep(
            args.runs_dir, args.output, games=args.games, seed=args.seed,
            models=tuple(dict.fromkeys(args.models)), backbones=tuple(dict.fromkeys(args.backbones)),
            training_opponents=tuple(dict.fromkeys(args.training_opponents)), stages=tuple(dict.fromkeys(args.stages)),
        )
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.error(str(error))
    print(f"Saved win rates to {args.output}")


if __name__ == "__main__":
    main()
