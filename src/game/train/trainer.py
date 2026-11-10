# builtin
from typing import Literal

# external

# internal
from src.rl.train import EpisodicTrainer
from src.game.elements import GameState, GameAction
from src.game.environment import GameEnvironment
from src.game.agent import GameAgent


class GameTrainer(EpisodicTrainer):
    def __init__(self, save_path: str, mode: Literal["policy", "action_value"], **agent_kwargs):
        self._mode: Literal["policy", "action_value"] = mode
        self._agent_kwargs = dict(agent_kwargs)
        self._current_player = 1
        super().__init__(save_path)

    def _setup_environment(self):
        self._environment = GameEnvironment()

    def _setup_agent(self):
        self._agent: GameAgent = GameAgent(
            player_index=self._current_player, 
            weights_path=f"{self._save_path}/parameters",
            mode=self._mode,
            **self._agent_kwargs,
        )
        
    def _before_episode(self):
        self._current_player: int = 1
        self._turn_moves_left: int = 1
        self._agent.set_player_index(self._current_player)
        self._previous_record: dict[int, tuple[GameState, GameAction, float] | None] = {
            1: None,
            2: None
        }
        
    def _update_nonterminal(
        self, 
        step: int, 
        state: GameState, 
        action: GameAction, 
        new_state: GameState, 
        reward: float
    ):
        next_index = new_state.get_player_index()
        if self._previous_record[next_index] is not None:
            prev_state, prev_action, prev_reward = self._previous_record[next_index]

            self._agent.set_player_index(next_index)
            diagnostics = self._agent.improve(prev_state, prev_action, new_state, prev_reward)
            self._logger.log_dict(diagnostics, episode=self.train_episode, timestep=step)

            self._agent.set_player_index(action.player_index)
            self._previous_record[next_index] = None

        if new_state.is_terminal():
            self._agent.set_player_index(action.player_index)
            diagnostics = self._agent.improve(state, action, new_state, reward)
            self._logger.log_dict(diagnostics, episode=self.train_episode, timestep=step)
        else:
            self._previous_record[action.player_index] = (state, action, reward)
    
    def _update_terminal(
        self, 
        step: int, 
        state: GameState, 
        action: GameAction, 
        new_state: GameState, 
        reward: float
    ):
        return super()._update_terminal(step, state, action, new_state, reward)
    
    def _after_step(self):
        self._turn_moves_left -= 1
        
        if self._turn_moves_left == 0:
            self._current_player = 2 if (self._current_player == 1) else 1
            self._agent.set_player_index(self._current_player)
            self._turn_moves_left = 2
