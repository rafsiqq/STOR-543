# builtin
from dataclasses import dataclass

# external
import torch
from torch import nn

# internal
from src.game.agent.agent import GameAgent
from src.game.collect import GameTrajectoryAdapter, GameTransition
from src.game.elements import GameState
from src.rl.agent.agent import Agent
from src.rl.agent.selection import ActMode, SelectionStrategy
from src.rl.experience import Decision, StepRecord


@dataclass(frozen=True)
class OpponentDecision(Decision):
    pass


class MixedOpponentAgent(Agent):
    def __init__(self, agent: GameAgent, opponent: Agent, *, rate: float = 0.5):
        if isinstance(rate, bool) or not 0.0 < rate <= 1.0:
            raise ValueError("Opponent rate must be greater than 0 and at most 1")
        self.agent = agent
        self.opponent = opponent
        self.rate = rate
        self.opponent_seat: int | None = None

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
        device = self.generator.device if self.generator is not None else "cpu"
        uses_opponent, plays_first = torch.rand(2, generator=self.generator, device=device).tolist()
        self.opponent_seat = None if uses_opponent >= self.rate else 1 if plays_first < 0.5 else 2

    def act(self, state: GameState, *, mode: ActMode = "collect") -> Decision:
        if state.get_player_index() == self.opponent_seat:
            return OpponentDecision(self.opponent.act(state, mode=mode).action_taken)
        return self.agent.act(state, mode=mode)


class LearnerSeatAdapter(GameTrajectoryAdapter):
    def adapt_records(self, records: list[StepRecord]) -> list[GameTransition]:
        return [
            transition for transition in super().adapt_records(records)
            if not isinstance(transition.decision, OpponentDecision)
        ]
