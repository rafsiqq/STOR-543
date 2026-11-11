# builtin

# external

# internal
from src.rl.elements import Reward
from src.game.elements.state import GameState, GameAction
from src.game.constants import WIN_REWARD, DRAW_REWARD, LOSS_REWARD


class GameReward(Reward):
    def __init__(self, next_state: GameState):
        self.player_1_reward: int = 0.0
        self.player_2_reward: int = 0.0
        
        if next_state.is_terminal():
            win_index = next_state.get_win_index()
            
            if win_index is not None:
                if win_index == 1:
                    self.player_1_reward = WIN_REWARD
                    self.player_2_reward = LOSS_REWARD
                else:
                    self.player_1_reward = LOSS_REWARD
                    self.player_2_reward = WIN_REWARD
            else:
                self.player_1_reward = DRAW_REWARD
                self.player_2_reward = DRAW_REWARD
        
    def get_reward_for(self, player_index: int) -> int:
        if player_index == 1:
            return self.player_1_reward
        elif player_index == 2:
            return self.player_2_reward
        else:
            raise ValueError(f"Invalid player index: {player_index}")
        
    def get_reward_from(self, state: GameState, action: GameAction):
        if not state.get_player_index() == action.player_index:
            raise RuntimeError("Mismatched player index reward evaluation")
        
        return self.get_reward_for(state.get_player_index())