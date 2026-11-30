# builtin
import argparse
from pathlib import Path

# external
import torch

# internal
from src.game.agent import GameAgent, TacticalAgent
from src.game.environment import GameEnvironment
from src.game.models import GameLinearModel, build_model, model_spec, spec_options
from src.rl.agent.selection import EpsilonGreedy, PolicySampling, SelectionStrategy, UniformRandom
from src.rl.train.checkpoint import load_checkpoint


def greedy_strategy(algorithm: str) -> SelectionStrategy:
    heads = model_spec(algorithm)["heads"]
    if "policy" in heads:
        return PolicySampling()
    if "action_value" in heads:
        return EpsilonGreedy(epsilon=0.0)
    raise ValueError("Checkpoint has no policy or action-value head to choose moves with")


def evaluate(
    checkpoint_path: str | Path,
    *,
    games: int = 20,
    seed: int = 543,
    opponent: str = "random",
    mistake_rate: float = 0.0,
    algorithm: str | None = None,
) -> dict[str, int]:
    if opponent not in ("random", "tactical"):
        raise ValueError("opponent must be 'random' or 'tactical'")
    if type(games) is not int or games < 2:
        raise ValueError("games must be an integer of at least two to evaluate both seats")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if algorithm is not None:
        model_spec(algorithm)
    checkpoint = load_checkpoint(checkpoint_path)
    if algorithm is not None and checkpoint["metadata"]["algorithm"] != algorithm:
        raise ValueError(f"Checkpoint is not a compatible {algorithm.upper()} model")
    algorithm = checkpoint["metadata"]["algorithm"]
    model_options = spec_options(checkpoint["metadata"]["model_spec"])
    if checkpoint["metadata"]["model_spec"] != model_spec(algorithm, **model_options):
        raise ValueError("Checkpoint does not match a supported model for its algorithm")
    strategy = greedy_strategy(algorithm)
    model = build_model(algorithm, **model_options)
    model.load_state_dict(checkpoint["learner"]["model"], strict=True)
    model.eval()
    greedy = GameAgent(
        model, strategy,
        generator=torch.Generator(device="cpu").manual_seed(seed),
    )
    opponent_generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    rival = (
        TacticalAgent(mistake_rate=mistake_rate, generator=opponent_generator) if opponent == "tactical"
        else GameAgent(GameLinearModel(action_value=True), UniformRandom(), generator=opponent_generator)
    )
    environment = GameEnvironment()
    results = {"wins": 0, "draws": 0, "losses": 0}
    for game in range(games):
        model_player = 1 if game % 2 == 0 else 2
        environment.reset()
        while not environment.is_episode_over():
            state = environment.get_current_state()
            agent = greedy if state.get_player_index() == model_player else rival
            environment.step(agent.act(state, mode="evaluate").action_taken)
        winner = environment.get_current_state().get_win_index()
        if winner is None:
            results["draws"] += 1
        elif winner == model_player:
            results["wins"] += 1
        else:
            results["losses"] += 1
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained model against a random or tactical opponent from both seats")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/dqn/checkpoint.pt"))
    parser.add_argument("--algorithm", help="Require the checkpoint to match this algorithm")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed", type=int, default=543)
    parser.add_argument("--opponent", choices=("random", "tactical"), default="random")
    parser.add_argument("--mistake-rate", type=float, default=0.0)
    args = parser.parse_args(argv)
    try:
        results = evaluate(
            args.checkpoint, games=args.games, seed=args.seed,
            opponent=args.opponent, mistake_rate=args.mistake_rate, algorithm=args.algorithm,
        )
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.error(str(error))
    print(
        f"games={args.games} wins={results['wins']} "
        f"draws={results['draws']} losses={results['losses']}"
    )


if __name__ == "__main__":
    main()
