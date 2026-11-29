# builtin
import argparse
from pathlib import Path

# external
import torch

# internal
from src.game.agent import GameAgent
from src.game.environment import GameEnvironment
from src.game.models import GameLinearModel, build_model, model_spec, spec_options
from src.rl.agent.selection import EpsilonGreedy, UniformRandom
from src.rl.train.checkpoint import load_checkpoint


def evaluate(checkpoint_path: str | Path, *, games: int = 20, seed: int = 543) -> dict[str, int]:
    if type(games) is not int or games < 2:
        raise ValueError("games must be an integer of at least two to evaluate both seats")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    checkpoint = load_checkpoint(checkpoint_path)
    model_options = spec_options(checkpoint["metadata"]["model_spec"])
    if (
        checkpoint["metadata"]["algorithm"] != "dqn"
        or checkpoint["metadata"]["model_spec"] != model_spec("dqn", **model_options)
    ):
        raise ValueError("Checkpoint is not a compatible DQN model")
    model = build_model("dqn", **model_options)
    model.load_state_dict(checkpoint["learner"]["model"], strict=True)
    model.eval()
    greedy = GameAgent(
        model, EpsilonGreedy(epsilon=0.0),
        generator=torch.Generator(device="cpu").manual_seed(seed),
    )
    random = GameAgent(
        GameLinearModel(action_value=True), UniformRandom(),
        generator=torch.Generator(device="cpu").manual_seed(seed + 1),
    )
    environment = GameEnvironment()
    results = {"wins": 0, "draws": 0, "losses": 0}
    for game in range(games):
        dqn_player = 1 if game % 2 == 0 else 2
        environment.reset()
        while not environment.is_episode_over():
            state = environment.get_current_state()
            agent = greedy if state.get_player_index() == dqn_player else random
            environment.step(agent.act(state, mode="evaluate").action_taken)
        winner = environment.get_current_state().get_win_index()
        if winner is None:
            results["draws"] += 1
        elif winner == dqn_player:
            results["wins"] += 1
        else:
            results["losses"] += 1
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate DQN against uniform random from both seats")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/dqn/checkpoint.pt"))
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed", type=int, default=543)
    args = parser.parse_args(argv)
    try:
        results = evaluate(args.checkpoint, games=args.games, seed=args.seed)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.error(str(error))
    print(
        f"games={args.games} wins={results['wins']} "
        f"draws={results['draws']} losses={results['losses']}"
    )


if __name__ == "__main__":
    main()
