# builtin

# external
import torch

# internal
from src.game.collect import GameTransition
from src.game.elements import GameAction, GameState
from src.game.models import GameObservationEncoder
from src.rl.experience import LearningTransition


class GameTransitionEncoder:
    def __init__(self, encoder: GameObservationEncoder | None = None):
        self.encoder = encoder if encoder is not None else GameObservationEncoder()

    def encode(
        self,
        transition: GameTransition,
        *,
        episode_id: int | str,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> LearningTransition:
        player = transition.player_index
        action_index = self._action_index(transition.decision.action_taken, transition.state, player)
        next_action_index = None
        if transition.next_decision is not None:
            next_action_index = self._action_index(
                transition.next_decision.action_taken, transition.next_state, player
            )
        observations = self.encoder.encode_batch(
            [transition.state, transition.next_state],
            player_indices=[player, player],
            device=device,
            dtype=dtype,
        )
        return LearningTransition(
            observation=observations[:1],
            action_index=action_index,
            reward=transition.reward,
            next_observation=observations[1:],
            terminated=transition.terminated,
            truncated=transition.truncated,
            trajectory_id=(episode_id, player),
            decision_index=transition.decision_index,
            legal_mask=torch.tensor(transition.state.get_legal_action_mask(), device=device),
            next_action_index=next_action_index,
            decision_steps=transition.decision_steps,
            next_legal_mask=torch.tensor(
                transition.next_state.get_legal_action_mask(), device=device
            ),
        )

    def _action_index(self, action: GameAction, state: GameState, player: int) -> int:
        if not isinstance(action, GameAction) or action.player_index != player:
            raise ValueError("Transition action must use the declared player perspective")
        if action not in state.get_valid_actions():
            raise ValueError("Transition action must be legal in its decision state")
        return action.flattened_index()
