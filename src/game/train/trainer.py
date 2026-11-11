# builtin
from typing import Literal

# external

# internal
from src.rl.train import EpisodicTrainer, StepHistory
from src.game.elements import GameState, GameAction, GameReward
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
        self._player_histories: dict[int, StepHistory] = {
            1: StepHistory(),
            2: StepHistory(),
        }
        
    def _update_nonterminal(
        self, 
        step: int, 
        state: GameState, 
        action: GameAction, 
        _new_state: GameState, 
        reward: GameReward
    ):
        update_index = action.player_index
        self._player_histories[update_index].append_next(state, action, reward)
        
        self._train_steps(update_index, step)
    
    def _update_terminal(
        self, 
        step: int, 
        state: GameState, 
        action: GameAction, 
        new_state: GameState, 
        reward: GameReward
    ):
        self._player_histories[action.player_index].append_next(state, action, reward)
        
        self._player_histories[1].append_terminal(new_state, reward)
        self._player_histories[2].append_terminal(new_state, reward)
        
        for player_index in [1, 2]:
            self._train_steps(player_index, step)

    def _train_steps(self, player_index: int, timestep: int):
        self._agent.set_player_index(player_index)
        for step in self._player_histories[player_index].get_unprocessed_update_steps():
            diagnostics = self._agent.improve(
                step.state, 
                step.action, 
                step.next_state, 
                step.reward,
                step.next_action
            )
            self._logger.log_dict(diagnostics, episode=self.train_episode, timestep=timestep)
            step.processed = True
    
    def _after_step(self):
        self._turn_moves_left -= 1
        
        if self._turn_moves_left == 0:
            self._current_player = 2 if (self._current_player == 1) else 1
            self._agent.set_player_index(self._current_player)
            self._turn_moves_left = 2
