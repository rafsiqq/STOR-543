# builtin

# external
import torch
from torch import nn

# internal
from src.game.elements import GameAction, GameState
from src.game.models import GameObservationEncoder
from src.rl.agent.agent import Agent
from src.rl.agent.selection import ActMode, SelectionStrategy
from src.rl.experience import ModelDecision
from src.rl.models import Prediction


class GameAgent(Agent):
    def __init__(
        self,
        model: nn.Module,
        strategy: SelectionStrategy,
        *,
        encoder: GameObservationEncoder | None = None,
        generator: torch.Generator | None = None,
    ):
        self.model = model
        self.strategy = strategy
        self.encoder = encoder if encoder is not None else GameObservationEncoder()
        self.generator = generator

    def act(self, state: GameState, *, mode: ActMode = "collect") -> ModelDecision:
        if mode not in ("collect", "evaluate"):
            raise ValueError(f"Unknown action mode: {mode!r}")
        if state.is_terminal():
            raise ValueError("Cannot act on a terminal state")
        parameter = next(self.model.parameters())
        observation = self.encoder.encode(state, device=parameter.device, dtype=parameter.dtype)
        legal_mask = torch.tensor(state.get_legal_action_mask(), device=parameter.device)
        module_modes = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            with torch.no_grad():
                prediction: Prediction = self.model(observation)
                selection = self.strategy.select(
                    prediction, legal_mask, mode=mode, generator=self.generator
                )
                value = None if prediction.values is None else float(prediction.values[0].item())
        finally:
            for module, training in module_modes:
                module.training = training
        if not 0 <= selection.index < legal_mask.numel() or not legal_mask[selection.index].item():
            raise ValueError("Selection strategy returned an illegal action")
        return ModelDecision(
            action_taken=GameAction.from_flattened_index(state.get_player_index(), selection.index),
            log_probability=selection.log_probability,
            value=value,
        )
