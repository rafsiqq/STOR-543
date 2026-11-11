"""Load configured models once and expose public method metadata."""

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from src.game.agent import GameAgent
from src.game.constants import BOARD_SIZE, FEATURE_IN_DIM, POLICY_OUT_DIM
from src.game.elements import GameState


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_BOARD_SIZE = 19


class RouteConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')

    id: str = Field(pattern=r'^[a-z][a-z0-9_-]*$')
    name: str = Field(min_length=1)
    run_dir: Path
    mode: Literal['policy', 'action_value']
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
        parameters = run_dir / 'parameters'
        expected = (
            {'policy_weights.npy': (FEATURE_IN_DIM, POLICY_OUT_DIM),
             'value_weights.npy': (FEATURE_IN_DIM, 1)}
            if config.mode == 'policy' else {'q_weights.npy': (FEATURE_IN_DIM, 1)}
        )
        # Serving must never silently fall back to randomly initialized weights.
        for filename, shape in expected.items():
            weights = np.load(parameters / filename, allow_pickle=False)
            if weights.shape != shape or not np.issubdtype(weights.dtype, np.floating) or not np.isfinite(weights).all():
                raise ValueError(f'{parameters / filename}: expected finite floating weights with shape {shape}')
        # Inference reads these instances; requests never change the player index.
        self.agents = {
            player: GameAgent(player_index=player, weights_path=str(parameters), mode=config.mode)
            for player in (1, 2)
        }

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
        action = self.agents[player].decide_inference(state)
        return action.flattened_index()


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
        except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
            raise ValueError(f'Cannot load route config {path}: {error}') from error
    return methods


def builtin_methods() -> list[dict]:
    sizes = list(range(1, MAX_BOARD_SIZE + 1))
    return [
        {'id': 'human', 'name': 'Human', 'input': 'human', 'board_sizes': sizes},
        {'id': 'random', 'name': 'Random', 'input': 'computer',
         'route': '/api/move/random', 'board_sizes': sizes},
    ]
