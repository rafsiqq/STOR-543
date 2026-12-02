# builtin
import argparse
from itertools import product
import json
from math import isfinite
from pathlib import Path

# external
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# internal


MODELS = {
    "sarsa": "SARSA",
    "double_dqn": "Double DQN",
    "ppo": "PPO",
    "klent": "KLENT",
    "alphazero": "AlphaZero",
}
CONFIGS = (
    ("feedforward", "self_play", "Feedforward · Self-play"),
    ("feedforward", "tactical", "Feedforward · Tactical"),
    ("resnet", "self_play", "ResNet · Self-play"),
    ("resnet", "tactical", "ResNet · Tactical"),
)
STAGES = (1000, 2000, 3000)
TACTICAL_PERCENTAGES = (0, 20, 40, 60, 80, 100)
STAGE_COLORS = ("#4477AA", "#228877", "#CC6677")


def load_results(path: str | Path, tactical_percentages: tuple[int, ...]) -> dict:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if report.get("schema_version") != 1:
        raise ValueError("Expected evaluation JSON schema_version 1")
    results = {}
    for row in report["results"]:
        key = (row["model"], row["backbone"], row["training_opponent"],
               row["checkpoint_episodes"], row["tactical_percent"])
        if key[-1] not in tactical_percentages:
            continue
        if key in results:
            raise ValueError(f"Duplicate evaluation result: {key}")
        rate = row["win_rate"]
        if not isinstance(rate, (int, float)) or not isfinite(rate) or not 0 <= rate <= 1:
            raise ValueError(f"Invalid win rate for {key}: {rate}")
        results[key] = row
    missing = [
        (model, backbone, opponent, stage, percent)
        for model, (backbone, opponent, _), stage, percent
        in product(MODELS, CONFIGS, STAGES, tactical_percentages)
        if (model, backbone, opponent, stage, percent) not in results
    ]
    if missing:
        raise ValueError(f"Missing {len(missing)} evaluation results; first missing result: {missing[0]}")
    return results


def create_grid(results: dict, tactical_percent: int):
    fig, axes = plt.subplots(5, 4, figsize=(15, 12), sharex=True, sharey=True)
    fig.patch.set_facecolor("#FAFBFD")
    games = set()
    for row_index, (model, label) in enumerate(MODELS.items()):
        for column_index, (backbone, opponent, title) in enumerate(CONFIGS):
            ax = axes[row_index, column_index]
            rows = [results[(model, backbone, opponent, stage, tactical_percent)] for stage in STAGES]
            rates = [row["win_rate"] for row in rows]
            games.update(row["games"] for row in rows)
            ax.bar(range(3), rates, color=STAGE_COLORS, width=0.58, zorder=3)
            for index, rate in enumerate(rates):
                inside = rate > 0.9
                ax.text(index, rate - 0.04 if inside else rate + 0.025, f"{rate:.0%}",
                        ha="center", va="top" if inside else "bottom", fontsize=10,
                        color="white" if inside else "#25324A", fontweight="bold")
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_xticks(range(3), [f"{stage:,}" for stage in STAGES])
            ax.tick_params(axis="both", labelsize=9, length=0, pad=5, colors="#4B5563")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E3E8EF", linewidth=0.7)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#CBD5E1")
            if row_index == 0:
                ax.set_title(title, fontsize=12, fontweight="bold", pad=14, color="#25324A")
            if column_index == 0:
                ax.set_ylabel(label, fontsize=12, fontweight="bold", labelpad=14, color="#25324A")
    sample_size = f"{next(iter(games))} games per bar" if len(games) == 1 else "Games per bar vary"
    opponent_label = "random (0% tactical)" if tactical_percent == 0 else f"{tactical_percent}% tactical"
    fig.suptitle(f"Win rates against {opponent_label}", x=0.08, y=0.97,
                 ha="left", fontsize=23, fontweight="bold", color="#172033")
    fig.text(0.08, 0.93, f"Rows: models  ·  Columns: backbone and training opponent  ·  {sample_size}",
             fontsize=11, color="#526078")
    fig.supxlabel("Training games at checkpoint", y=0.045, fontsize=12, color="#25324A")
    fig.supylabel("Win rate", x=0.012, fontsize=12, color="#25324A")
    fig.text(0.08, 0.012,
             f"Opponent: {tactical_percent}% tactical moves, {100 - tactical_percent}% random moves.  "
             "Win rate = wins / all games; draws count as non-wins.", fontsize=10, color="#526078")
    fig.subplots_adjust(left=0.10, right=0.98, top=0.87, bottom=0.10, hspace=0.28, wspace=0.16)
    return fig


def generate_plots(
    input_path: str | Path = "reports/evaluation/win_rates.json",
    output_dir: str | Path = "reports/evaluation/plots",
    *,
    tactical_percentages: tuple[int, ...] = TACTICAL_PERCENTAGES,
) -> list[Path]:
    if not tactical_percentages or any(rate not in TACTICAL_PERCENTAGES for rate in tactical_percentages):
        raise ValueError("Choose tactical percentages from 0, 20, 40, 60, 80, 100")
    tactical_percentages = tuple(dict.fromkeys(tactical_percentages))
    results = load_results(input_path, tactical_percentages)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for percent in tactical_percentages:
        figure = create_grid(results, percent)
        path = output_dir / f"win_rates_tactical_{percent:03d}.png"
        try:
            figure.savefig(path, dpi=180, facecolor=figure.get_facecolor())
        finally:
            plt.close(figure)
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot six model/configuration grids from evaluation results")
    parser.add_argument("--input", type=Path, default=Path("reports/evaluation/win_rates.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/evaluation/plots"))
    parser.add_argument("--tactical-percentages", type=int, nargs="+", choices=TACTICAL_PERCENTAGES,
                        default=TACTICAL_PERCENTAGES)
    args = parser.parse_args(argv)
    try:
        paths = generate_plots(args.input, args.output_dir, tactical_percentages=tuple(args.tactical_percentages))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    for path in paths:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
