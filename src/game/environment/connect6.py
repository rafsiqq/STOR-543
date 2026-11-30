# builtin

# external
import torch

# internal
from src.game.constants import WIN_COUNT
from src.game.elements import GameAction, GameState
from src.game.environment.simulator import GameSimulator
from src.rl.environment import EpisodicRLEnvironment


class GameEnvironment(EpisodicRLEnvironment):
    def __init__(self, *, random_opening_stones: int = 0, generator: torch.Generator | None = None):
        super().__init__(GameSimulator())
        if type(random_opening_stones) is not int or not 0 <= random_opening_stones < 2 * WIN_COUNT - 1:
            raise ValueError(f"random_opening_stones must be an integer from 0 to {2 * WIN_COUNT - 2}")
        self.random_opening_stones = random_opening_stones
        self.generator = generator

    def reset(self) -> GameState:
        self.current_state = GameState()
        self.truncated = False
        if self.random_opening_stones:
            for _ in range(self._draw(self.random_opening_stones + 1)):
                legal = self.current_state.get_legal_action_mask().nonzero()[0]
                index = int(legal[self._draw(len(legal))])
                self.step(GameAction.from_flattened_index(self.current_state.get_player_index(), index))
        return self.current_state

    def _draw(self, upper: int) -> int:
        device = self.generator.device if self.generator is not None else "cpu"
        return int(torch.randint(upper, (1,), generator=self.generator, device=device).item())
