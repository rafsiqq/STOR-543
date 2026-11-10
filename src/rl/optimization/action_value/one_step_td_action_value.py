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

    def improve(self, old_state: State, action: Action, new_state: State, reward: Reward, next_action: Action | None = None) -> dict:
        q_previous = float(self._q_function.evaluate(old_state, action))
        reward_value = reward.get_reward_from(old_state, action)
        if new_state.is_terminal():
            target = reward_value
        elif next_action is not None:
            q_next = float(self._q_function.evaluate(new_state, next_action))
            target = reward_value + self._discount * q_next
        else:
            raise RuntimeError("Next action not provided for update that requires that record")
        
        delta = target - q_previous

        grad = self._q_function.get_gradient(old_state, action)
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
