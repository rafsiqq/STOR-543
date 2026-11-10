# builtin
from pathlib import Path
from typing import Any, Literal, Mapping
        
# external

# internal
from src.rl.agent import Agent
from src.rl.optimization import OptimizationMethod, OneStepActorCritic, OneStepTDActionValue

from src.game.agent.epsilon_greedy_policy import GameEpsilonGreedyPolicy
from src.game.agent.parametrized_policy import GameParametrizedPolicy
from src.game.agent.value_function import GameValueFunction
from src.game.agent.action_value_function import GameQFunction

from src.game.elements import GameState, GameAction


class GameAgent(Agent):
    def __init__(
        self, 
        player_index: int, 
        weights_path: str | None = None,
        mode: Literal["policy", "action_value"] = "policy",
        *,
        policy_kwargs: Mapping[str, Any] | None = None,
        optimization_kwargs: Mapping[str, Any] | None = None,
        value_function_kwargs: Mapping[str, Any] | None = None,
        q_function_kwargs: Mapping[str, Any] | None = None,
    ):
        super().__init__()
        
        if mode not in ("policy", "action_value"):
            raise ValueError(f"Unknown agent mode: {mode!r}; expected 'policy' or 'action_value'")
        if mode == "policy" and q_function_kwargs:
            raise ValueError("q_function_kwargs requires action_value mode")
        if mode == "action_value" and value_function_kwargs:
            raise ValueError("value_function_kwargs requires policy mode")
        
        self._player_index: int = player_index
        self._mode: Literal["policy", "action_value"] = mode

        if mode == "action_value":
            self._q_function = GameQFunction(player_index=player_index, **(q_function_kwargs or {}))
            self._policy = GameEpsilonGreedyPolicy(
                player_index=player_index, 
                q_function=self._q_function, 
                **{"epsilon": 0.2, "epsilon_min": 0.01, "epsilon_decay": 0.999, **(policy_kwargs or {})},
            )
            self._optimization_method = OneStepTDActionValue(
                policy=self._policy, 
                q_function=self._q_function, 
                **{"discount": 0.99, "step_size": 0.01, **(optimization_kwargs or {})},
            )
            self._value_function = None
        else:
            self._policy = GameParametrizedPolicy(player_index=player_index, **(policy_kwargs or {}))
            self._value_function = GameValueFunction(player_index=player_index, **(value_function_kwargs or {}))
            self._optimization_method = OneStepActorCritic(
                policy=self._policy, 
                value_function=self._value_function, 
                **{
                    "discount": 0.99, "policy_step_size": 0.02, "value_step_size": 0.02,
                    **(optimization_kwargs or {}),
                },
            )
            self._q_function = None

        if weights_path is not None:
            self.load_parameters(weights_path)
    
    @property
    def policy(self) -> GameParametrizedPolicy | GameEpsilonGreedyPolicy:
        return self._policy
    
    @property
    def value_function(self) -> GameValueFunction | None:
        return self._value_function

    @property
    def q_function(self) -> GameQFunction | None:
        return self._q_function
    
    @property
    def optimization_method(self) -> OptimizationMethod:
        return self._optimization_method
    
    def set_player_index(self, player_index: int):
        self._player_index = player_index
        self._policy.set_player_index(player_index)
        
        if self._value_function is not None:
            self._value_function.set_player_index(player_index)
            
        if self._q_function is not None:
            self._q_function.set_player_index(player_index)
    
    def get_player_index(self) -> int:
        return self._player_index
    
    def decide_train(self, state: GameState) -> GameAction:
        return self._policy.choose_action(state)
    
    def decide_inference(self, state: GameState) -> GameAction:
        if isinstance(self._policy, GameEpsilonGreedyPolicy):
            return self._policy.choose_action_inference(state)
        
        return self._policy.choose_action(state)
    
    def save_parameters(self, path: str):
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)

        self.policy.save_parameters(p)

        if self.value_function is not None:
            self.value_function.save_parameters(p)

        if self.q_function is not None:
            self.q_function.save_parameters(p)

    def load_parameters(self, path: str):
        p = Path(path)
        print(f"Loading parameters from: {p}")
        try:
            self.policy.load_parameters(p)
        except FileNotFoundError:
            pass

        if self.value_function is not None:
            try:
                self.value_function.load_parameters(p)
            except FileNotFoundError:
                pass

        if self.q_function is not None:
            try:
                self.q_function.load_parameters(p)
            except FileNotFoundError:
                pass
