# builtin

# external
import torch

# internal
from src.game.elements import GameAction, GameReward, GameState
from src.game.models import GameLinearModel, GameObservationEncoder
from src.rl.models import Prediction
from src.rl.plan.mcts import LeafEvaluation, MCTSAdapter


class Connect6MCTSAdapter(MCTSAdapter):

    def __init__(self, reference_player: int, evaluator_model: GameLinearModel):
        super().__init__()

        self.reference_player: int = reference_player
        self.encoder: GameObservationEncoder = GameObservationEncoder()
        self.evaluator: GameLinearModel = evaluator_model

    def get_selection_sign(self, state: GameState):
        return 1 if state.get_player_index() == self.reference_player else -1

    def evaluate(self, state: GameState) -> LeafEvaluation:
        if state.is_terminal():
            raise ValueError("Cannot evaluate a terminal state with the model")
        
        parameter = next(self.evaluator.parameters())
        state_tensor = self.encoder.encode(state, device=parameter.device, dtype=parameter.dtype)
        module_modes = [(module, module.training) for module in self.evaluator.modules()]
        
        try:
            self.evaluator.eval()
            with torch.no_grad():
                prediction: Prediction = self.evaluator(state_tensor)
                
                if prediction.values is None or prediction.policy_logits is None:
                    raise ValueError("MCTS evaluation requires policy and value heads")
                
                state_value = prediction.values[0].item()
                action_priors = self._convert_values_to_priors(state, prediction.policy_logits)
        finally:
            for module, training in module_modes:
                module.training = training

        if state.get_player_index() != self.reference_player:
            return LeafEvaluation(-state_value, action_priors)

        return LeafEvaluation(state_value, action_priors)

    def _convert_values_to_priors(self, state: GameState, policy_logits: torch.Tensor) -> dict[GameAction, float]:
        logits = policy_logits[0]
        legal_mask = torch.tensor(state.get_legal_action_mask(), device=logits.device)
        probabilities = logits.masked_fill(~legal_mask, -torch.inf).softmax(dim=0).cpu()
        return {
            action: probabilities[action.flattened_index()].item()
            for action in state.get_valid_actions()
        }

    def process_reward(self, reward: GameReward) -> float:
        return reward.get_reward_for(self.reference_player)
