# builtin
from pathlib import Path

# external
import torch

# internal
from src.game.agent import GameAgent, LearnerSeatAdapter, MixedOpponentAgent, TacticalAgent
from src.game.collect import GameCollector, GameTrajectoryAdapter, GameTransition
from src.game.environment import GameEnvironment
from src.game.learn import GameTransitionEncoder, ShapedTransitionEncoder
from src.game.models import build_checkpoint_model, model_spec
from src.game.models.specification import validate_spec
from src.game.train.opponent import opponent_options
from src.game.train.optimizer import configure_optimizer
from src.game.train.initialization import initialize_model
from src.rl.agent.selection import EpsilonGreedy, KLENTSampling, PolicySampling, UniformRandom
from src.rl.experience import StepRecord
from src.rl.learn import (
    DQN, KLENT, OneStepActorCritic, OneStepSARSA, ProximalPolicyOptimization, SARSALambda, TDLambda,
)
from src.rl.train import EpisodicTrainer


class GameTrainer(EpisodicTrainer[GameTransition]):
    def __init__(
        self,
        save_path: str,
        algorithm: str,
        *,
        model: str | None = None,
        device: str = "cpu",
        seed: int | None = None,
        learner_kwargs: dict | None = None,
        optimizer: dict | None = None,
        strategy_kwargs: dict | None = None,
        model_kwargs: dict | None = None,
        environment_kwargs: dict | None = None,
        opponent_kwargs: dict | None = None,
        opponent: str | None = None,
        shaping_kwargs: dict | None = None,
        initial_model: str | None = None,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.999,
        resume: bool = False,
        checkpoint_interval: int = 100,
        checkpoint_episodes: list[int] | None = None,
        plot_metrics: bool = True,
    ):
        spec = model_spec(algorithm, model, **(model_kwargs or {}))
        self.model_spec = spec
        if not 0 <= epsilon_min <= 1 or not 0 < epsilon_decay <= 1:
            raise ValueError("Invalid epsilon schedule")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer or null")
        destination = Path(save_path)
        if not resume and (destination / "checkpoint.pt").exists():
            raise ValueError("Checkpoint already exists; enable resume or choose a new save_path")
        if (destination / "parameters").exists() and not (destination / "checkpoint.pt").exists():
            raise ValueError("Legacy NumPy run; choose a new save_path for Torch training")
        if seed is not None:
            torch.manual_seed(seed)
        model = build_checkpoint_model(spec, algorithm=algorithm, device=device)
        self.initial_model = initial_model
        if initial_model is not None and not resume:
            initialize_model(model, initial_model, device=device)
        learner_kwargs, self.optimizer_spec = configure_optimizer(model, algorithm, optimizer, learner_kwargs)
        strategy_type = {
            "sarsa": EpsilonGreedy,
            "sarsa_lambda": EpsilonGreedy,
            "dqn": EpsilonGreedy,
            "actor_critic": PolicySampling,
            "ppo": PolicySampling,
            "td_lambda": UniformRandom,
            "klent": KLENTSampling,
        }[algorithm]
        strategy = strategy_type(**(strategy_kwargs or {}))
        if isinstance(strategy, EpsilonGreedy) and epsilon_min > strategy.epsilon:
            raise ValueError("epsilon_min must not exceed the initial epsilon")
        generator = torch.Generator(device=device)
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)
        agent = GameAgent(model, strategy, generator=generator)
        learner_type = {
            "sarsa": OneStepSARSA,
            "sarsa_lambda": SARSALambda,
            "actor_critic": OneStepActorCritic,
            "td_lambda": TDLambda,
            "dqn": DQN,
            "ppo": ProximalPolicyOptimization,
            "klent": KLENT,
        }[algorithm]
        if algorithm in ("dqn", "ppo"):
            learner = learner_type(
                model,
                seed=None if seed is None else seed + 1,
                **(learner_kwargs or {}),
            )
        elif algorithm == "klent":
            learner = learner_type(
                model,
                alpha=strategy.alpha,
                beta=strategy.beta,
                seed=None if seed is None else seed + 1,
                **(learner_kwargs or {}),
            )
        else:
            learner = learner_type(model, **(learner_kwargs or {}))
        self.algorithm = algorithm
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.environment_kwargs = dict(environment_kwargs or {})
        environment = GameEnvironment(**self.environment_kwargs, generator=generator)
        self.opponent = opponent
        self.opponent_kwargs = opponent_options(opponent, opponent_kwargs)
        self.shaping_kwargs = dict(shaping_kwargs or {})
        transition_encoder = GameTransitionEncoder()
        if self.shaping_kwargs:
            transition_encoder = ShapedTransitionEncoder(**self.shaping_kwargs, discount=learner.discount)
        adapter = GameTrajectoryAdapter()
        if self.opponent_kwargs:
            options = dict(self.opponent_kwargs)
            if options.pop("type", None) != "tactical":
                raise ValueError("opponent_kwargs type must be 'tactical'")
            mixing = {
                name: options.pop(name)
                for name in ("rate", "move_share", "max_move_share", "share_gain", "share_smoothing", "share_target", "share_floor", "share_floor_episodes", "mistake_rate_final", "mistake_rate_episodes")
                if name in options
            }
            agent = MixedOpponentAgent(agent, TacticalAgent(**options, generator=generator), **mixing)
            adapter = LearnerSeatAdapter()
        super().__init__(
            save_path,
            collector=GameCollector(agent, environment),
            adapter=adapter,
            encode_transition=transition_encoder.encode,
            learner=learner,
            reward_metrics=self._reward_metrics,
            checkpoint_interval=checkpoint_interval,
            checkpoint_episodes=checkpoint_episodes,
            plot_metrics=plot_metrics,
        )
        if resume:
            self.load_checkpoint()

    def run_train_episode(self) -> dict[str, float]:
        agent = self.collector.agent
        if not isinstance(agent, MixedOpponentAgent):
            return super().run_train_episode()
        agent.start_episode()
        metrics = super().run_train_episode()
        agent.update_mistake_rate()
        if self.opponent == "tactical":
            self.logger.log_scalar("opponent_mistake_rate", agent.opponent.mistake_rate, episode=self.completed_episodes)
        if agent.opponent_seat is not None:
            agent.record_result(metrics["result_vs_opponent"])
            self.logger.log_scalar("opponent_move_share", agent.move_share, episode=self.completed_episodes)
            self.logger.log_scalar("smoothed_result_vs_opponent", agent.smoothed_result, episode=self.completed_episodes)
        return metrics

    def _reward_metrics(self, record: StepRecord) -> dict[str, float]:
        metrics = {
            f"episode_reward/player_{player}": record.result.reward.get_reward_for(player)
            for player in (1, 2)
        }
        opponent_seat = getattr(self.collector.agent, "opponent_seat", None)
        if opponent_seat is not None:
            metrics["result_vs_opponent"] = record.result.reward.get_reward_for(3 - opponent_seat)
        return metrics

    def _after_episode(self):
        strategy = self.collector.agent.strategy
        if isinstance(strategy, EpsilonGreedy):
            strategy.epsilon = max(self.epsilon_min, strategy.epsilon * self.epsilon_decay)
            self.logger.log_scalar("epsilon", strategy.epsilon, episode=self.completed_episodes)

    def _checkpoint_metadata(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "model_spec": self.learner.model.spec,
            **({"checkpoint_episodes": list(self.checkpoint_episodes)} if self.checkpoint_episodes else {}),
            **({"optimizer_spec": self.optimizer_spec} if self.optimizer_spec is not None else {}),
            **({"opponent_mode": self.opponent} if self.opponent is not None else {}),
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
        } | ({"environment": self.environment_kwargs} if self.environment_kwargs else {}) | (
            {"opponent": self.opponent_kwargs} if self.opponent_kwargs else {}
        ) | ({"shaping": self.shaping_kwargs} if self.shaping_kwargs else {}) | (
            {"initial_model": self.initial_model} if self.initial_model else {}
        )

    def _strategy_state(self) -> dict:
        agent = self.collector.agent
        state = {"epsilon": agent.strategy.epsilon} if isinstance(agent.strategy, EpsilonGreedy) else {}
        if isinstance(agent, MixedOpponentAgent):
            state["opponent"] = agent.state_dict()
        return state

    def _restore_metadata(self, metadata: dict):
        if "version" in self.model_spec:
            validate_spec(metadata.get("model_spec"), algorithm=self.algorithm)
        super()._restore_metadata(metadata)

    def _restore_strategy_state(self, state: dict):
        strategy = self.collector.agent.strategy
        if isinstance(strategy, EpsilonGreedy):
            strategy.epsilon = state["epsilon"]
        if isinstance(self.collector.agent, MixedOpponentAgent) and "opponent" in state:
            self.collector.agent.load_state_dict(state["opponent"])
