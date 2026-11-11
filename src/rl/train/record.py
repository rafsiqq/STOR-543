# builtin
from dataclasses import dataclass

# external

# internal
from src.rl.elements import State, Action, Reward


@dataclass
class StepRecord:
    state: State
    action: Action
    reward: Reward
    next_state: State | None = None
    next_action: Action | None = None
    processed: bool = False
    
    def is_update_ready(self) -> bool:
        return self.next_state is not None and (
            self.next_state.is_terminal() or self.next_action is not None
        )
        
    def set_next_transition(self, next_state: State, next_action: Action):
        self.next_state = next_state
        self.next_action = next_action
        
    def set_terminal_state(self, terminal_state: State, override_reward: Reward | None = None):
        self.next_state = terminal_state
        self.next_action = None
        
        if override_reward is not None:
            self.reward = override_reward
