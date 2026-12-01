# builtin
from math import isclose, isfinite

# external

# internal
from src.game.collect.search.sample import GameSearchSample
from src.game.elements import GameAction, GameReward, GameState
from src.rl.collect import TrajectoryAdapter
from src.rl.experience import StepRecord
from src.rl.plan import SearchDecision


class GameSearchTrajectoryAdapter(TrajectoryAdapter[GameSearchSample]):
    def __init__(self, *, excluded_decision_type: type | None = None):
        self.excluded_decision_type = excluded_decision_type

    def adapt_records(self, records: list[StepRecord]) -> list[GameSearchSample]:
        if not records:
            return []
        for index, record in enumerate(records):
            if not isinstance(record.state, GameState) or not isinstance(record.result.next_state, GameState):
                raise ValueError("Search trajectories require GameState snapshots")
            if index < len(records) - 1:
                if record.result.terminated or record.result.truncated:
                    raise ValueError("Search trajectories must contain a single game")
                if record.result.next_state.get_state_key() != records[index + 1].state.get_state_key():
                    raise ValueError("Search trajectory states must be consecutive")

        final = records[-1].result
        if not final.terminated:
            return []
        if not final.next_state.is_terminal() or not isinstance(final.reward, GameReward):
            raise ValueError("Completed search trajectories require a terminal game outcome")

        samples = []
        for index, record in enumerate(records):
            decision = record.decision
            if self.excluded_decision_type is not None and isinstance(decision, self.excluded_decision_type):
                continue
            if not isinstance(decision, SearchDecision):
                raise ValueError("Search trajectories require SearchDecision records")
            state = record.state
            if decision.search_result.starting_state.get_state_key() != state.get_state_key():
                raise ValueError("Search result must describe the recorded decision state")
            legal_actions = set(state.get_valid_actions())
            if not isinstance(decision.action_taken, GameAction) or decision.action_taken not in legal_actions:
                raise ValueError("Search trajectory action must be legal for the acting player")
            target = dict(decision.search_result.get_action_probabilities())
            if not target or any(action not in legal_actions for action in target):
                raise ValueError("Search policy targets must contain only legal actions")
            if any(not isfinite(value) or value < 0 for value in target.values()):
                raise ValueError("Search policy targets must be finite and nonnegative")
            if not isclose(sum(target.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("Search policy targets must sum to one")
            player = state.get_player_index()
            samples.append(GameSearchSample(
                state=state,
                policy_target=target,
                outcome=float(final.reward.get_reward_for(player)),
                player_index=player,
                decision_index=index,
            ))
        return samples
