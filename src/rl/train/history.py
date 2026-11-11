# builtin

# external

# internal
from src.rl.elements import State, Action, Reward
from src.rl.train.record import StepRecord


class StepHistory:
    def __init__(self):
        self.history: list[StepRecord] = []
        
    def append_next(self, state: State, action: Action, reward: Reward):
        if len(self.history) > 0:
            self.history[0].set_next_transition(state, action)
            
        self.history.insert(0, StepRecord(state, action, reward))
        
    def append_terminal(self, next_state: State, *, override_reward: Reward | None = None):
        if len(self.history) > 0:
            self.history[0].set_terminal_state(next_state, override_reward=override_reward)
        
    def get_update_steps(self) -> list[StepRecord]:
        return [record for record in self.history if record.is_update_ready()]
    
    def get_unprocessed_update_steps(self) -> list[StepRecord]:
        return [record for record in self.history if record.is_update_ready() and not record.processed]
