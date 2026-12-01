# builtin
import argparse
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

# external
import yaml

# internal
from scripts.train import load_config
from src.game.train.opponent import DEFAULT_TACTICAL_SCHEDULE


ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("feedforward", "resnet")
OPPONENTS = ("self_play", "tactical")


def training_runs(paths: list[Path], *, resume: bool = False) -> list[dict]:
    runs = []
    destinations = set()
    for path in paths:
        options, episodes = load_config(path)
        if options.get("initial_model") or options.get("model_kwargs"):
            raise ValueError("Parallel backbone comparisons require no initial_model or model_kwargs")
        base = Path(options["save_path"])
        if base.name in OPPONENTS and base.parent.name in FAMILIES:
            base = base.parent.parent
        if not base.is_absolute():
            base = ROOT / base
        for family in FAMILIES:
            for opponent in OPPONENTS:
                config = deepcopy(options)
                destination = (base / family / opponent).resolve()
                if destination in destinations:
                    raise ValueError(f"Duplicate output directory: {destination}")
                destinations.add(destination)
                config.update(model=family, opponent=opponent, save_path=str(destination),
                              num_episodes=episodes, resume=resume or options.get("resume", False))
                if opponent == "self_play":
                    config.pop("opponent_kwargs", None)
                else:
                    config.setdefault("opponent_kwargs", dict(DEFAULT_TACTICAL_SCHEDULE))
                if (destination / "checkpoint.pt").exists() and not config["resume"]:
                    raise ValueError(f"Checkpoint exists at {destination}; use --resume or a new save_path")
                if config["resume"] and not (destination / "checkpoint.pt").is_file():
                    raise ValueError(f"Cannot resume without a checkpoint at {destination}")
                runs.append(config)
    return runs


def launch(runs: list[dict], *, jobs: int, threads: int) -> int:
    environment = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                       OPENBLAS_NUM_THREADS=str(threads), PYTHONUNBUFFERED="1")
    pending = iter(runs)
    active = []
    failures = 0
    exhausted = False
    try:
        while active or not exhausted:
            while len(active) < jobs and not exhausted:
                config = next(pending, None)
                if config is None:
                    exhausted = True
                    break
                destination = Path(config["save_path"])
                destination.mkdir(parents=True, exist_ok=True)
                path = destination / "training.yaml"
                path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
                with (destination / "train.log").open("a", encoding="utf-8") as log:
                    process = subprocess.Popen(
                        [sys.executable, "-m", "scripts.train", str(path)], cwd=ROOT,
                        env=environment, stdout=log, stderr=subprocess.STDOUT,
                    )
                active.append((process, destination))
                print(f"Started {destination}; output: {destination / 'train.log'}", flush=True)
            for process, destination in active[:]:
                if (code := process.poll()) is not None:
                    failures += code != 0
                    print(f"Finished {destination}: exit={code}", flush=True)
                    active.remove((process, destination))
            if active:
                sleep(0.2)
    finally:
        for process, _ in active:
            if process.poll() is None:
                process.terminate()
        for process, _ in active:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    return int(failures > 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train feedforward/ResNet × self-play/tactical in parallel")
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--jobs", type=int, default=4, help="Maximum concurrent training processes (default: 4)")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per process (default: 1)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the runs without writing or starting training")
    args = parser.parse_args(argv)
    try:
        if args.jobs < 1 or args.threads < 1:
            raise ValueError("jobs and threads must be positive")
        runs = training_runs(args.configs, resume=args.resume)
        if args.dry_run:
            for config in runs:
                print(yaml.safe_dump(config, sort_keys=False), end="---\n")
            return 0
        return launch(runs, jobs=args.jobs, threads=args.threads)
    except KeyboardInterrupt:
        print("Stopped training processes; resume from their latest saved checkpoints.", file=sys.stderr)
        return 130
    except (OSError, yaml.YAMLError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
