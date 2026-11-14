# builtin

# external

# internal
from src.rl.elements import State, Action
from src.rl.environment import Simulator, StepResult


class SimulationSession:
    def __init__(self, simulator: Simulator):
        self.simulator: Simulator = simulator
        self.tracking_state: State | None = None
        
    def set_tracking_state(self, state: State):
        self.tracking_state = state
        
    def model_step(self, action: Action) -> StepResult:
        if self.tracking_state is None:
            raise RuntimeError("Cannot model transition when tracking state is None")
        
        result = self.simulator.transition(self.tracking_state, action)
        self.tracking_state = result.next_state
        
        return result