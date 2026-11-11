# builtin
from dataclasses import dataclass
from typing import Literal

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
    
    def is_update_ready(self, update_type: Literal["nonterminal", "terminal"]) -> bool:
        if update_type == "nonterminal":
            return self.next_state is not None and self.next_action is not None
        else:
            return self.next_state is not None
        
    def set_next_transition(self, next_state: State, next_action: Action):
        self.next_state = next_state
        self.next_action = next_action
        
    def set_terminal_state(self, terminal_state: State, override_reward: Reward | None = None):
        self.next_state = terminal_state
        
        if override_reward is not None:
            self.reward = override_reward