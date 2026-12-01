# builtin
from dataclasses import dataclass

# external
import torch
from torch import nn

# internal
from src.game.agent.tactical import TacticalAgent
from src.game.collect import GameTrajectoryAdapter, GameTransition
from src.game.elements import GameState
from src.rl.agent.agent import Agent
from src.rl.agent.selection import ActMode, SelectionStrategy
from src.rl.experience import Decision, StepRecord


@dataclass(frozen=True)
class OpponentDecision(Decision):
    pass


class MixedOpponentAgent(Agent):
    def __init__(
        self,
        agent: Agent,
        opponent: Agent,
        *,
        rate: float = 0.5,
        move_share: float = 1.0,
        max_move_share: float = 1.0,
        share_gain: float = 0.0,
        share_smoothing: float = 0.02,
        share_target: float = 0.0,
        share_floor: float = 0.0,
        share_floor_episodes: int = 1,
        mistake_rate_final: float | None = None,
        mistake_rate_episodes: int = 2500,
    ):
        if isinstance(rate, bool) or not 0.0 < rate <= 1.0:
            raise ValueError("Opponent rate must be greater than 0 and at most 1")
        if not 0.0 <= move_share <= max_move_share <= 1.0 or max_move_share == 0.0:
            raise ValueError("Opponent move shares must satisfy 0 <= move_share <= max_move_share <= 1")
        if not 0.0 <= share_gain <= 1.0 or not -1.0 <= share_target <= 1.0:
            raise ValueError("share_gain must lie in [0, 1] and share_target in [-1, 1]")
        if not 0.0 < share_smoothing <= 1.0:
            raise ValueError("share_smoothing must be greater than 0 and at most 1")
        self.agent = agent
        self.opponent = opponent
        self.rate = rate
        self.move_share = move_share
        self.max_move_share = max_move_share
        if not 0.0 <= share_floor <= max_move_share:
            raise ValueError("share_floor must lie between 0 and max_move_share")
        if type(share_floor_episodes) is not int or share_floor_episodes < 1:
            raise ValueError("share_floor_episodes must be a positive integer")
        self.initial_share = move_share
        self.share_floor = share_floor
        self.share_floor_episodes = share_floor_episodes
        self.episodes = 0
        self.share_gain = share_gain
        self.share_smoothing = share_smoothing
        self.share_target = share_target
        self.smoothed_result = -1.0
        self.opponent_seat: int | None = None
        if mistake_rate_final is not None and (
            not isinstance(opponent, TacticalAgent)
            or isinstance(mistake_rate_final, bool)
            or not isinstance(mistake_rate_final, (int, float))
            or not 0.0 <= mistake_rate_final <= opponent.mistake_rate
        ):
            raise ValueError("mistake_rate_final must lie between 0 and the tactical opponent's initial mistake_rate")
        if type(mistake_rate_episodes) is not int or mistake_rate_episodes < 1:
            raise ValueError("mistake_rate_episodes must be a positive integer")
        self.mistake_rate_final = mistake_rate_final
        self.mistake_rate_episodes = mistake_rate_episodes
        self.initial_mistake_rate = opponent.mistake_rate if isinstance(opponent, TacticalAgent) else None

    @property
    def model(self) -> nn.Module:
        return self.agent.model

    @property
    def strategy(self) -> SelectionStrategy:
        return self.agent.strategy

    @property
    def generator(self) -> torch.Generator | None:
        return self.agent.generator

    def start_episode(self):
        self.update_mistake_rate()
        device = self.generator.device if self.generator is not None else "cpu"
        uses_opponent, plays_first = torch.rand(2, generator=self.generator, device=device).tolist()
        self.opponent_seat = None if uses_opponent >= self.rate else 1 if plays_first < 0.5 else 2
        self.episodes += 1
        progress = min(1.0, self.episodes / self.share_floor_episodes)
        floor = self.initial_share + progress * (self.share_floor - self.initial_share)
        self.move_share = max(self.move_share, floor)

    def update_mistake_rate(self):
        if self.mistake_rate_final is not None:
            progress = min(1.0, self.episodes / self.mistake_rate_episodes)
            self.opponent.mistake_rate = (
                self.initial_mistake_rate * (1.0 - progress) + self.mistake_rate_final * progress
            )

    def act(self, state: GameState, *, mode: ActMode = "collect") -> Decision:
        if state.get_player_index() != self.opponent_seat:
            return self.agent.act(state, mode=mode)
        mover = self.opponent if self._uniform() < self.move_share else self.agent
        return OpponentDecision(mover.act(state, mode=mode).action_taken)

    def record_result(self, result: float):
        self.smoothed_result += self.share_smoothing * (result - self.smoothed_result)
        lead = max(0.0, self.smoothed_result - self.share_target)
        self.move_share = min(self.max_move_share, self.move_share + self.share_gain * lead)

    def state_dict(self) -> dict:
        return {"move_share": self.move_share, "smoothed_result": self.smoothed_result, "episodes": self.episodes}

    def load_state_dict(self, state: dict):
        self.move_share = state["move_share"]
        self.smoothed_result = state["smoothed_result"]
        self.episodes = state.get("episodes", 0)
        self.update_mistake_rate()

    def _uniform(self) -> float:
        device = self.generator.device if self.generator is not None else "cpu"
        return float(torch.rand((), generator=self.generator, device=device).item())


class LearnerSeatAdapter(GameTrajectoryAdapter):
    def adapt_records(self, records: list[StepRecord]) -> list[GameTransition]:
        return [
            transition for transition in super().adapt_records(records)
            if not isinstance(transition.decision, OpponentDecision)
        ]
