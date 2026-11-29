# builtin
from dataclasses import replace
from typing import Any

# external
import numpy as np
import torch

# internal
from src.game.collect.search_sample import GameSearchSample
from src.game.elements import GameAction, GameState
from src.rl.experience import SampleReplayBuffer


class GameSearchReplayBuffer(SampleReplayBuffer[GameSearchSample]):
    def _copy_item(self, sample: GameSearchSample) -> GameSearchSample:
        return replace(sample, policy_target=dict(sample.policy_target))

    def _serialize(self, sample: GameSearchSample) -> dict[str, Any]:
        return {
            "board": torch.tensor(sample.state.board.astype(np.uint8)),
            "policy_target": [
                (action.player_index, action.move, probability)
                for action, probability in sample.policy_target.items()
            ],
            "outcome": sample.outcome,
            "player_index": sample.player_index,
            "decision_index": sample.decision_index,
        }

    def _deserialize(self, item: dict[str, Any]) -> GameSearchSample:
        return GameSearchSample(
            state=GameState(item["board"].cpu().numpy()),
            policy_target={
                GameAction(player, tuple(move)): probability
                for player, move, probability in item["policy_target"]
            },
            outcome=item["outcome"],
            player_index=item["player_index"],
            decision_index=item["decision_index"],
        )
