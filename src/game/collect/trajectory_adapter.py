# builtin
from dataclasses import dataclass

# external

# internal
from src.game.collect.transition import GameTransition
from src.game.elements import GameAction, GameReward, GameState
from src.rl.collect.trajectory_adapter import TrajectoryAdapter
from src.rl.experience import StepRecord


@dataclass
class PendingTransition:
    record: StepRecord
    decision_index: int
    reward: float = 0.0
    environment_steps: int = 0


class GameTrajectoryAdapter(TrajectoryAdapter[GameTransition]):
    def adapt_records(self, records: list[StepRecord]) -> list[GameTransition]:
        pending: dict[int, PendingTransition] = {}
        transitions = []
        for index, record in enumerate(records):
            self._validate_record(record)
            player = record.decision.action_taken.player_index
            pending[player] = PendingTransition(record, index)
            result = record.result
            for owner, interval in pending.items():
                interval.reward += result.reward.get_reward_for(owner)
                interval.environment_steps += 1

            ended = result.terminated or result.truncated
            ready = list(pending) if ended else [result.next_state.get_player_index()]
            for owner in ready:
                interval = pending.pop(owner, None)
                if interval is None:
                    continue
                next_decision = None
                if not ended and index + 1 < len(records):
                    next_decision = records[index + 1].decision
                transitions.append(GameTransition(
                    state=interval.record.state,
                    decision=interval.record.decision,
                    reward=interval.reward,
                    next_state=result.next_state,
                    player_index=owner,
                    terminated=result.terminated,
                    truncated=result.truncated,
                    environment_steps=interval.environment_steps,
                    decision_index=interval.decision_index,
                    next_decision=next_decision,
                ))
        return transitions

    def _validate_record(self, record: StepRecord):
        if not isinstance(record.state, GameState) or not isinstance(record.result.next_state, GameState):
            raise ValueError("Game trajectories require GameState snapshots")
        action = record.decision.action_taken
        if not isinstance(action, GameAction) or action.player_index != record.state.get_player_index():
            raise ValueError("Game trajectory action does not match the acting player")
        if not isinstance(record.result.reward, GameReward):
            raise ValueError("Game trajectories require player-specific GameReward outcomes")
