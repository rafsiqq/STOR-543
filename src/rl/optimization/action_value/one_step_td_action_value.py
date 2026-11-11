# builtin
from __future__ import annotations

# external
import numpy as np

# internal
from src.rl.elements import State, Action, Reward
from src.rl.agent import ActionValuePolicy, ActionValueFunction
from src.rl.optimization.action_value.action_value_method import ActionValueMethod


class OneStepTDActionValue(ActionValueMethod):
    def __init__(
        self,
        policy: ActionValuePolicy,
        q_function: ActionValueFunction,
        discount: float,
        step_size: float,
    ):
        super().__init__(discount, step_size)

        self._policy = policy
        self._q_function = q_function

    @property
    def policy(self) -> ActionValuePolicy:
        return self._policy

    @property
    def q_function(self) -> ActionValueFunction:
        return self._q_function

    def reset(self):
        return

    def improve(self, state: State, action: Action, reward: Reward, next_state: State, next_action: Action | None = None) -> dict:
        q_previous = float(self._q_function.evaluate(state, action))
        reward_value = reward.get_reward_from(state, action)
        if next_state.is_terminal():
            target = reward_value
        elif next_action is not None:
            q_next = float(self._q_function.evaluate(next_state, next_action))
            target = reward_value + self._discount * q_next
        else:
            raise RuntimeError("Next action not provided for update that requires that record")
        
        delta = target - q_previous

        grad = self._q_function.get_gradient(state, action)
        q_update = self._step_size * delta * grad
        self._q_function.update(q_update)
        self._policy.after_step()

        try:
            metrics = {
                "delta": float(delta),
                "q_update_norm": float(np.linalg.norm(q_update)),
            }
        except Exception:
            metrics = {"delta": float(delta)}

        return metrics
