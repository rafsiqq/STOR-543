# builtin
from collections.abc import Callable
from pathlib import Path
from typing import Generic, TypeVar

# external
import torch
from tqdm import tqdm

# internal
from src.rl.collect import Collector, TrajectoryAdapter
from src.rl.experience import LearningTransition, StepRecord
from src.rl.learn import Learner
from src.rl.log import Logger
from src.rl.train.checkpoint import CHECKPOINT_VERSION, load_checkpoint, save_checkpoint, validate_milestones


Transition = TypeVar("Transition")


class EpisodicTrainer(Generic[Transition]):
    def __init__(
        self,
        save_path: str | Path,
        *,
        collector: Collector,
        adapter: TrajectoryAdapter[Transition],
        encode_transition: Callable[..., LearningTransition],
        learner: Learner,
        reward_metrics: Callable[[StepRecord], dict[str, float]] | None = None,
        checkpoint_interval: int = 100,
        checkpoint_episodes: list[int] | None = None,
        plot_metrics: bool = True,
    ):
        if type(checkpoint_interval) is not int or checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be a positive integer")
        if collector.agent.model is not learner.model:
            raise ValueError("Agent and learner must share the same model")
        self.save_path = Path(save_path)
        self.collector = collector
        self.adapter = adapter
        self.encode_transition = encode_transition
        self.learner = learner
        self.reward_metrics = reward_metrics
        self.checkpoint_interval = checkpoint_interval
        self.checkpoint_episodes = validate_milestones([] if checkpoint_episodes is None else checkpoint_episodes)
        self.plot_metrics = plot_metrics
        self.logger = Logger(save_dir=str(self.save_path / "logs"))
        self.completed_episodes = 0
        self.environment_steps = 0
        self.learner_updates = 0
        self._running_episode = False

    @property
    def checkpoint_path(self) -> Path:
        return self.save_path / "checkpoint.pt"

    def run_train_episode(self) -> dict[str, float]:
        if self._running_episode:
            raise RuntimeError("An episode is already running")
        self._running_episode = True
        episode = self.completed_episodes + 1
        self.collector.reset()
        self.learner.reset()
        episode_metrics = {}
        while not self.collector.environment.is_episode_over():
            records = self.collector.collect_trajectory(lambda steps, state: steps >= 1)
            if not records:
                raise RuntimeError("Collection made no progress before the episode ended")
            self.environment_steps += len(records)
            if self.reward_metrics is not None:
                for record in records:
                    for name, value in self.reward_metrics(record).items():
                        episode_metrics[name] = episode_metrics.get(name, 0.0) + value
            parameter = next(self.learner.model.parameters())
            for transition in self.collector.get_trajectory(self.adapter):
                sample = self.encode_transition(
                    transition, episode_id=episode, device=parameter.device, dtype=parameter.dtype
                )
                metrics = self.learner.update(sample)
                if metrics.get("updated", 0.0):
                    self.learner_updates += 1
                    self.logger.log_dict(metrics, episode=episode, timestep=len(self.collector.trajectory))
        finished = self.learner.finish_episode()
        if finished is not None:
            self.learner_updates += int(finished.get("updated", 0.0))
            self.logger.log_dict(finished, episode=episode)
        episode_metrics["episode_length"] = len(self.collector.trajectory)
        self.logger.log_dict(episode_metrics, episode=episode)
        self.completed_episodes = episode
        self._after_episode()
        self._running_episode = False
        return episode_metrics

    def _after_episode(self):
        pass

    def train_multiple(self, num_episodes: int):
        if type(num_episodes) is not int or num_episodes < 1:
            raise ValueError("num_episodes must be a positive integer")
        final_episode = self.completed_episodes + num_episodes
        for _ in tqdm(range(num_episodes)):
            self.run_train_episode()
            if self.completed_episodes < final_episode and (
                self.completed_episodes % self.checkpoint_interval == 0 or self.completed_episodes in self.checkpoint_episodes
            ):
                self.save_results(plot=False)
        self.save_results()

    def train_until(self, num_episodes: int):
        if type(num_episodes) is not int or num_episodes < 1 or num_episodes < self.completed_episodes:
            raise ValueError("num_episodes must be positive and at least the restored episode count")
        validate_milestones(self.checkpoint_episodes, total=num_episodes)
        remaining = num_episodes - self.completed_episodes
        if remaining:
            self.train_multiple(remaining)

    def _checkpoint_metadata(self) -> dict:
        return {}

    def _restore_metadata(self, metadata: dict):
        if metadata != self._checkpoint_metadata():
            raise ValueError("Checkpoint does not match this trainer's configuration")

    def _strategy_state(self) -> dict:
        return {}

    def _restore_strategy_state(self, state: dict):
        pass

    def save_results(self, *, plot: bool | None = None):
        if self._running_episode:
            raise RuntimeError("Checkpoints are supported only between episodes")
        self.save_path.mkdir(parents=True, exist_ok=True)
        generator = self.collector.agent.generator
        checkpoint = {
            "format_version": CHECKPOINT_VERSION,
            "metadata": self._checkpoint_metadata(),
            "learner": self.learner.state_dict(),
            "completed_episodes": self.completed_episodes,
            "environment_steps": self.environment_steps,
            "learner_updates": self.learner_updates,
            "strategy": self._strategy_state(),
            "generator_state": generator.get_state() if generator is not None else None,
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
        if self._running_episode:
            raise RuntimeError("Cannot load a checkpoint during an episode")
        checkpoint = load_checkpoint(path if path is not None else self.checkpoint_path)
        self._restore_metadata(checkpoint["metadata"])
        self.learner.load_state_dict(checkpoint["learner"])
        self.completed_episodes = checkpoint["completed_episodes"]
        self.environment_steps = checkpoint["environment_steps"]
        self.learner_updates = checkpoint["learner_updates"]
        self._restore_strategy_state(checkpoint["strategy"])
        generator = self.collector.agent.generator
        if generator is not None and checkpoint["generator_state"] is not None:
            generator.set_state(checkpoint["generator_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and checkpoint["cuda_rng_states"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        self.logger.load_state_dict(checkpoint["logs"])
