# builtin
from pathlib import Path
from threading import Lock
from typing import Literal

# external
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

# internal
from src.game.agent import GameAgent
from src.game.constants import BOARD_SIZE
from src.game.models import build_model, model_spec
from src.rl.agent.selection import EpsilonGreedy, PolicySampling
from src.rl.train.checkpoint import load_checkpoint
from src.game.elements import GameState


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_BOARD_SIZE = 19


class RouteConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')

    id: str = Field(pattern=r'^[a-z][a-z0-9_-]*$')
    name: str = Field(min_length=1)
    run_dir: Path
    algorithm: Literal['actor_critic', 'sarsa', 'sarsa_lambda', 'dqn', 'ppo']
    board_sizes: list[Literal[19, 13, 9]] = Field(default_factory=lambda: [BOARD_SIZE], min_length=1)

    @model_validator(mode='after')
    def validate_model_board_size(self):
        if self.board_sizes != [BOARD_SIZE]:
            raise ValueError(f'The current model architecture requires board_sizes: [{BOARD_SIZE}]')
        return self


class ModelMethod:
    def __init__(self, config: RouteConfig):
        self.config = config
        run_dir = config.run_dir
        if not run_dir.is_absolute():
            run_dir = PROJECT_ROOT / run_dir
        checkpoint = load_checkpoint(run_dir / 'checkpoint.pt')
        metadata = checkpoint['metadata']
        if metadata['algorithm'] != config.algorithm or metadata['model_spec'] != model_spec(config.algorithm):
            raise ValueError('Checkpoint architecture or algorithm does not match route configuration')
        model = build_model(config.algorithm)
        weights = checkpoint['learner']['model']
        for name, tensor in weights.items():
            if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point() or not torch.isfinite(tensor).all():
                raise ValueError(f'{name}: expected finite floating-point Torch weights')
        model.load_state_dict(weights, strict=True)
        model.eval()
        strategies = {
            'actor_critic': PolicySampling(),
            'sarsa': EpsilonGreedy(epsilon=0.0),
            'sarsa_lambda': EpsilonGreedy(epsilon=0.0),
            'dqn': EpsilonGreedy(epsilon=0.0),
            'ppo': PolicySampling(),
        }
        strategy = strategies[config.algorithm]
        self.agent = GameAgent(model, strategy)
        self._lock = Lock()

    def metadata(self) -> dict:
        return {
            'id': self.config.id, 'name': self.config.name, 'input': 'computer',
            'route': f'/api/move/{self.config.id}', 'board_sizes': self.config.board_sizes,
        }

    def suggest(self, board: list[list[int]], current_player: int) -> int | None:
        array = np.asarray(board, dtype=np.int8)
        state = GameState(np.where(array == -1, 2, array))
        if state.is_terminal():
            return None
        player = 1 if current_player == 1 else 2
        if player != state.get_player_index():
            raise ValueError('Requested player does not match the board turn')
        with self._lock:
            decision = self.agent.act(state, mode="evaluate")
        return decision.action_taken.flattened_index()


def load_methods(config_dir: Path) -> dict[str, ModelMethod]:
    if not config_dir.is_dir():
        raise ValueError(f'Route config directory does not exist: {config_dir}')
    methods = {}
    for path in sorted([*config_dir.glob('*.yaml'), *config_dir.glob('*.yml')]):
        try:
            config = RouteConfig.model_validate(yaml.safe_load(path.read_text(encoding='utf-8')))
            if config.id in ('human', 'random') or config.id in methods:
                raise ValueError(f'Duplicate or reserved method id: {config.id}')
            methods[config.id] = ModelMethod(config)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, yaml.YAMLError) as error:
            print(f'Cannot load route config {path}: {error}')
    return methods


def builtin_methods() -> list[dict]:
    sizes = list(range(1, MAX_BOARD_SIZE + 1))
    return [
        {'id': 'human', 'name': 'Human', 'input': 'human', 'board_sizes': sizes},
        {'id': 'random', 'name': 'Random', 'input': 'computer',
         'route': '/api/move/random', 'board_sizes': sizes},
    ]
