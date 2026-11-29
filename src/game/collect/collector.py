# builtin

# external

# internal
from src.game.environment import GameEnvironment
from src.rl.agent import Agent
from src.rl.collect import Collector


class GameCollector(Collector):
    def __init__(self, agent: Agent, environment: GameEnvironment | None = None):
        super().__init__(environment if environment is not None else GameEnvironment(), agent)
