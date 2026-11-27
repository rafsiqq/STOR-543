# builtin
from dataclasses import dataclass

# external

# internal
from src.rl.elements import Action
from src.rl.plan.search import SearchResult


@dataclass
class MCTSResult(SearchResult):
    action_probabilities: dict[Action, float]
    action_visit_counts: dict[Action, int]

    def get_action_probabilities(self) -> dict[Action, float]:
        return self.action_probabilities
