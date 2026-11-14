# builtin
from typing import Callable, TypeVar

# external

# internal
from src.rl.agent import Agent
from src.rl.agent.selection import ActMode
from src.rl.collect.trajectory_adapter import TrajectoryAdapter
from src.rl.elements import State
from src.rl.environment import EpisodicRLEnvironment
from src.rl.experience import StepRecord


Transition = TypeVar("Transition")


class Collector:
    def __init__(self, environment: EpisodicRLEnvironment, agent: Agent):
        self.environment = environment
        self.agent = agent
        self.trajectory: list[StepRecord] = []

    def reset(self) -> State:
        state = self.environment.reset()
        self.trajectory.clear()
        return state

    def collect_trajectory(
        self,
        should_stop: Callable[[int, State], bool],
        *,
        mode: ActMode = "collect",
    ) -> list[StepRecord]:
        steps = 0
        state = self.environment.get_current_state()
        records = []
        
        while not self.environment.is_episode_over() and not should_stop(steps, state):
            decision = self.agent.act(state, mode=mode)
            result = self.environment.step(decision.action_taken)
            
            record = StepRecord(state, decision, result)
            self.trajectory.append(record)
            
            records.append(record)
            state = result.next_state
            
            steps += 1
            
            if result.terminated or result.truncated:
                break
            
        return records

    def get_trajectory(self, adapter: TrajectoryAdapter[Transition]) -> list[Transition]:
        return adapter.adapt_records(self.trajectory)
