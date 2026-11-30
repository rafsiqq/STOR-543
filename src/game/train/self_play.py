# builtin
from dataclasses import asdict
from pathlib import Path

# external
import torch
from tqdm import tqdm

# internal
from src.game.collect import GameCollector, GameSearchReplayBuffer, GameSearchTrajectoryAdapter
from src.game.agent import MixedOpponentAgent, TacticalAgent
from src.game.agent.opponent import OpponentDecision
from src.game.constants import WIN_COUNT
from src.game.environment import GameSimulator
from src.game.learn import GameSearchSampleEncoder
from src.game.models import build_model
from src.game.models.specification import validate_spec
from src.game.plan.mcts_adapter import Connect6MCTSAdapter
from src.game.train.opponent import opponent_options
from src.game.train.optimizer import configure_optimizer
from src.game.train.initialization import initialize_model
from src.rl.agent.search_agent import SearchAgent
from src.rl.learn import SearchBatchLearner
from src.rl.log import Logger
from src.rl.plan.mcts import MCTSConfig, MonteCarloTreeSearch
from src.rl.train.checkpoint import CHECKPOINT_VERSION, load_checkpoint, save_checkpoint, validate_milestones


class GameSelfPlayTrainer:
    def __init__(
        self,
        save_path: str | Path,
        algorithm: str = "alphazero",
        *,
        model: str | None = None,
        device: str = "cpu",
        seed: int | None = None,
        reference_player: int = 1,
        games_per_round: int = 1,
        updates_per_round: int = 1,
        batch_size: int = 128,
        search_kwargs: dict | None = None,
        replay_kwargs: dict | None = None,
        learner_kwargs: dict | None = None,
        optimizer: dict | None = None,
        model_kwargs: dict | None = None,
        initial_model: str | None = None,
        opponent: str | None = None,
        opponent_kwargs: dict | None = None,
        checkpoint_interval: int = 10,
        checkpoint_episodes: list[int] | None = None,
        plot_metrics: bool = False,
        resume: bool = False,
    ):
        if algorithm != "alphazero":
            raise ValueError("Self-play training requires algorithm='alphazero'")
        for name, value in {
            "games_per_round": games_per_round, "updates_per_round": updates_per_round,
            "batch_size": batch_size, "checkpoint_interval": checkpoint_interval,
        }.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(reference_player) is not int or reference_player not in (1, 2):
            raise ValueError("reference_player must be 1 or 2")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer or null")
        if type(resume) is not bool or type(plot_metrics) is not bool:
            raise ValueError("resume and plot_metrics must be booleans")
        self.save_path = Path(save_path)
        if not resume and self.checkpoint_path.exists():
            raise ValueError("Checkpoint already exists; enable resume or choose a new save_path")
        if (self.save_path / "parameters").exists() and not self.checkpoint_path.exists():
            raise ValueError("Legacy NumPy run; choose a new save_path for self-play training")
        self.search_config = MCTSConfig(**({"max_simulations": 32} | (search_kwargs or {})))
        if type(self.search_config.max_simulations) is not int or self.search_config.max_simulations < 1:
            raise ValueError("max_simulations must be a positive integer")
        self.replay = GameSearchReplayBuffer(**(
            {"capacity": 50_000, "min_size": batch_size, "seed": seed} | (replay_kwargs or {})
        ))
        if batch_size > self.replay.capacity:
            raise ValueError("batch_size must not exceed replay capacity")
        if seed is not None:
            torch.manual_seed(seed)
        model = build_model("alphazero", model, device=device, **(model_kwargs or {}))
        self.initial_model = initial_model
        if initial_model is not None and not resume:
            initialize_model(model, initial_model, device=device)
        learner_kwargs, self.optimizer_spec = configure_optimizer(model, algorithm, optimizer, learner_kwargs)
        self.learner = SearchBatchLearner(model, **(learner_kwargs or {}))
        adapter = Connect6MCTSAdapter(reference_player, model)
        search = MonteCarloTreeSearch(self.search_config, GameSimulator(), adapter)
        generator = torch.Generator()
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)
        self.opponent = opponent
        self.opponent_kwargs = opponent_options(opponent, opponent_kwargs)
        agent = SearchAgent(search, generator=generator)
        if self.opponent_kwargs:
            if opponent != "tactical":
                raise ValueError("AlphaZero opponent_kwargs requires opponent='tactical'")
            agent = MixedOpponentAgent(
                agent, TacticalAgent(mistake_rate=self.opponent_kwargs["mistake_rate"], generator=generator),
                rate=1.0, share_floor=1.0,
                **{name: self.opponent_kwargs[name] for name in ("mistake_rate_final", "mistake_rate_episodes")
                   if name in self.opponent_kwargs},
            )
        self.collector = GameCollector(agent)
        self.trajectory_adapter = GameSearchTrajectoryAdapter(excluded_decision_type=OpponentDecision)
        self.encoder = GameSearchSampleEncoder()
        self.reference_player = reference_player
        self.games_per_round = games_per_round
        self.updates_per_round = updates_per_round
        self.batch_size = batch_size
        self.checkpoint_interval = checkpoint_interval
        self.checkpoint_episodes = validate_milestones([] if checkpoint_episodes is None else checkpoint_episodes)
        self.plot_metrics = plot_metrics
        self.completed_rounds = 0
        self.completed_episodes = 0
        self.environment_steps = 0
        self.generated_positions = 0
        self.sampled_positions = 0
        self._running_round = False
        self.logger = Logger(save_dir=str(self.save_path / "logs"))
        if resume:
            self.load_checkpoint()

    @property
    def checkpoint_path(self) -> Path:
        return self.save_path / "checkpoint.pt"

    @property
    def learner_updates(self) -> int:
        return self.learner.updates

    def run_train_round(self, *, games: int | None = None) -> dict[str, float]:
        games = self.games_per_round if games is None else games
        if type(games) is not int or not 1 <= games <= self.games_per_round:
            raise ValueError("games must be positive and at most games_per_round")
        if self._running_round:
            raise RuntimeError("A self-play round is already running or failed before completion")
        self._running_round = True
        new_positions = 0
        for _ in range(games):
            if isinstance(self.collector.agent, MixedOpponentAgent):
                self.collector.agent.start_episode()
            self.collector.reset()
            records = self.collector.collect_trajectory(lambda steps, state: False, mode="collect")
            if not records or not self.collector.environment.is_episode_over():
                raise RuntimeError("Self-play collection must finish a game")
            samples = self.collector.get_trajectory(self.trajectory_adapter)
            self.replay.extend(samples)
            self.completed_episodes += 1
            if isinstance(self.collector.agent, MixedOpponentAgent):
                self.collector.agent.update_mistake_rate()
                self.logger.log_scalar("opponent_mistake_rate", self.collector.agent.opponent.mistake_rate,
                                       episode=self.completed_episodes)
            self.environment_steps += len(records)
            self.generated_positions += len(samples)
            new_positions += len(samples)
            final = records[-1].result
            self.logger.log_dict({
                "episode_length": len(records), "training_positions": len(samples),
                "truncated": float(final.truncated),
                "outcome/player_1": final.reward.get_reward_for(1),
                "outcome/player_2": final.reward.get_reward_for(2),
            }, episode=self.completed_episodes)

        updates = 0
        mean_losses = {}
        if self.replay.can_sample(self.batch_size):
            parameter = next(self.learner.model.parameters())
            for _ in range(self.updates_per_round):
                batch = self.encoder.encode_batch(
                    self.replay.sample(self.batch_size), device=parameter.device, dtype=parameter.dtype,
                )
                metrics = self.learner.update(batch)
                self.sampled_positions += self.batch_size
                updates += 1
                self.logger.log_dict(
                    {f"train/{name}": value for name, value in metrics.items()},
                    episode=self.completed_episodes,
                )
                for name in ("loss", "policy_loss", "value_loss"):
                    mean_losses[name] = mean_losses.get(name, 0.0) + metrics[name] / self.updates_per_round
        self.completed_rounds += 1
        summary = {
            "round": float(self.completed_rounds), "games": float(games), "new_positions": float(new_positions),
            "replay_size": float(len(self.replay)), "updates": float(updates),
            "sampled_positions": float(updates * self.batch_size),
            "samples_per_new_position": updates * self.batch_size / new_positions if new_positions else 0.0,
        } | mean_losses
        self.logger.log_dict({f"round/{name}": value for name, value in summary.items()}, episode=self.completed_episodes)
        self._running_round = False
        return summary

    def train_multiple(self, num_rounds: int):
        if type(num_rounds) is not int or num_rounds < 1:
            raise ValueError("num_rounds must be a positive integer")
        for _ in tqdm(range(num_rounds)):
            self.run_train_round()
            if self.completed_rounds % self.checkpoint_interval == 0:
                self.save_results(plot=False)
        self.save_results()

    def train_until(self, num_episodes: int):
        if type(num_episodes) is not int or num_episodes < 1 or num_episodes < self.completed_episodes:
            raise ValueError("num_episodes must be positive and at least the restored episode count")
        validate_milestones(self.checkpoint_episodes, total=num_episodes)
        if num_episodes == self.completed_episodes:
            return
        with tqdm(total=num_episodes, initial=self.completed_episodes) as progress:
            while self.completed_episodes < num_episodes:
                boundary = min([num_episodes, *(n for n in self.checkpoint_episodes if n > self.completed_episodes)])
                games = min(self.games_per_round, boundary - self.completed_episodes)
                self.run_train_round(games=games)
                progress.update(games)
                if self.completed_episodes < num_episodes and (
                    self.completed_rounds % self.checkpoint_interval == 0 or self.completed_episodes in self.checkpoint_episodes
                ):
                    self.save_results(plot=False)
        self.save_results()

    def _checkpoint_metadata(self) -> dict:
        optimizer = self.learner.optimizer
        return {
            "algorithm": "alphazero",
            "model_spec": self.learner.model.spec,
            **({"initial_model": self.initial_model} if self.initial_model is not None else {}),
            **({"checkpoint_episodes": list(self.checkpoint_episodes)} if self.checkpoint_episodes else {}),
            **({"optimizer_spec": self.optimizer_spec} if self.optimizer_spec is not None else {}),
            **({"opponent_mode": self.opponent, "opponent": self.opponent_kwargs} if self.opponent is not None else {}),
            "win_count": WIN_COUNT,
            "reference_player": self.reference_player,
            "search": asdict(self.search_config),
            "games_per_round": self.games_per_round,
            "updates_per_round": self.updates_per_round,
            "batch_size": self.batch_size,
            "replay_capacity": self.replay.capacity,
            "replay_min_size": self.replay.min_size,
            "optimizer": type(optimizer).__name__,
            "optimizer_groups": [
                {name: value for name, value in group.items() if name != "params"}
                for group in optimizer.param_groups
            ],
            "value_loss_weight": self.learner.value_loss_weight,
            "max_grad_norm": self.learner.max_grad_norm,
        }

    def save_results(self, *, plot: bool | None = None):
        if self._running_round:
            raise RuntimeError("Self-play checkpoints are supported only between completed rounds")
        self.save_path.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "format_version": CHECKPOINT_VERSION,
            "metadata": self._checkpoint_metadata(),
            "learner": self.learner.state_dict(),
            **({"opponent_state": self.collector.agent.state_dict()} if isinstance(self.collector.agent, MixedOpponentAgent) else {}),
            "replay": self.replay.state_dict(),
            "counters": {name: getattr(self, name) for name in (
                "completed_rounds", "completed_episodes", "environment_steps",
                "generated_positions", "sampled_positions",
            )},
            "generator_state": self.collector.agent.generator.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if next(self.learner.model.parameters()).is_cuda else [],
            "logs": self.logger.state_dict(),
        }
        save_checkpoint(checkpoint, self.checkpoint_path, episode=self.completed_episodes, milestones=self.checkpoint_episodes)
        self.logger.save_csv()
        should_plot = self.plot_metrics if plot is None else plot
        if should_plot:
            self.logger.plot(rolling_window=5)

    def load_checkpoint(self, path: str | Path | None = None):
        if self._running_round:
            raise RuntimeError("Cannot restore a self-play checkpoint during a round")
        checkpoint = load_checkpoint(path if path is not None else self.checkpoint_path)
        if "version" in self.learner.model.spec:
            validate_spec(checkpoint["metadata"].get("model_spec"), algorithm="alphazero")
        if checkpoint["metadata"] != self._checkpoint_metadata():
            raise ValueError("Checkpoint does not match this self-play trainer's configuration")
        self.learner.load_state_dict(checkpoint["learner"])
        if isinstance(self.collector.agent, MixedOpponentAgent):
            self.collector.agent.load_state_dict(checkpoint["opponent_state"])
        self.replay.load_state_dict(checkpoint["replay"])
        for name in ("completed_rounds", "completed_episodes", "environment_steps", "generated_positions", "sampled_positions"):
            setattr(self, name, checkpoint["counters"][name])
        self.collector.agent.generator.set_state(checkpoint["generator_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and checkpoint["cuda_rng_states"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        self.logger.load_state_dict(checkpoint["logs"])
