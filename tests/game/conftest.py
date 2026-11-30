# builtin

# external
import pytest

# internal
from src.game.agent import GameAgent, TacticalAgent
from src.game.elements import GameAction
from src.rl.agent.search_agent import SearchAgent
from src.rl.experience import Decision
from src.rl.plan import SearchDecision


@pytest.fixture
def short_games(monkeypatch):
    moves = [(0, 0), (2, 0), (2, 1), (0, 1), (0, 2), (2, 2),
             (4, 0), (0, 3), (0, 4), (4, 1), (4, 2), (0, 5)]

    def action(state):
        return GameAction(state.get_player_index(), moves[int((state.board != 0).sum())])

    search_act = SearchAgent.act

    def search(self, state, **kwargs):
        decision = search_act(self, state, **kwargs)
        return SearchDecision(action(state), decision.search_result)

    monkeypatch.setattr(GameAgent, "act", lambda self, state, **kwargs: Decision(action(state)))
    monkeypatch.setattr(TacticalAgent, "act", lambda self, state, **kwargs: Decision(action(state)))
    monkeypatch.setattr(SearchAgent, "act", search)
