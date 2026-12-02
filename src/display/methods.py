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
from src.game.constants import BOARD_SIZE, WIN_COUNT
from src.game.environment import GameSimulator
from src.game.models import build_checkpoint_model
from src.game.plan.mcts_adapter import Connect6MCTSAdapter
from src.rl.agent.search_agent import SearchAgent
from src.rl.agent.selection import ActMode, EpsilonGreedy, KLENTSampling, PolicySampling
from src.rl.plan.mcts import MCTSConfig, MonteCarloTreeSearch
from src.rl.train.checkpoint import load_checkpoint
from src.game.elements import GameState


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_BOARD_SIZE = 19
METHOD_NAMES = {
    'actor_critic': 'Actor Critic', 'sarsa': 'SARSA', 'sarsa_lambda': 'SARSA Lambda',
    'dqn': 'DQN', 'ppo': 'PPO', 'klent': 'KLENT', 'alphazero': 'AlphaZero MCTS',
}
NETWORK_NAMES = {'cnn': 'Convolutional', 'feedforward': 'Feedforward', 'linear': 'Linear', 'conv_q': 'Convolutional', 'conv_policy_q': 'Convolutional', 'resnet': 'ResNet', 'restnet': 'ResTNet'}


class RouteConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')

    id: str = Field(pattern=r'^[a-z][a-z0-9_-]*$')
    name: str = Field(min_length=1)
    run_dir: Path | None = None
    checkpoint: Path | None = None
    algorithm: Literal['actor_critic', 'sarsa', 'sarsa_lambda', 'dqn', 'ppo', 'klent', 'alphazero']
    board_sizes: list[Literal[19, 13, 9]] = Field(default_factory=lambda: [BOARD_SIZE], min_length=1)
    max_simulations: int | None = Field(default=None, gt=0, strict=True)

    @model_validator(mode='after')
    def validate_model_board_size(self):
        if (self.run_dir is None) == (self.checkpoint is None):
            raise ValueError('Specify exactly one of run_dir or checkpoint')
        if self.board_sizes != [BOARD_SIZE]:
            raise ValueError(f'The current model architecture requires board_sizes: [{BOARD_SIZE}]')
        if self.max_simulations is not None and self.algorithm != 'alphazero':
            raise ValueError('max_simulations is only supported for alphazero routes')
        return self


class ModelMethod:
    def __init__(self, config: RouteConfig):
        self.config = config
        checkpoint_path = config.checkpoint if config.checkpoint is not None else config.run_dir / 'checkpoint.pt'
        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_ROOT / checkpoint_path
        checkpoint = load_checkpoint(checkpoint_path)
        metadata = checkpoint['metadata']
        if config.algorithm == 'alphazero':
            if metadata['win_count'] != WIN_COUNT:
                raise ValueError('Checkpoint game rules do not match Connect6')
        if metadata['algorithm'] != config.algorithm:
            raise ValueError('Checkpoint algorithm does not match route configuration')
        model = build_checkpoint_model(metadata['model_spec'], algorithm=config.algorithm)
        spec = metadata['model_spec']
        self.network = NETWORK_NAMES[spec.get('family', spec.get('architecture'))]
        weights = checkpoint['learner']['model']
        for name, tensor in weights.items():
            if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point() or not torch.isfinite(tensor).all():
                raise ValueError(f'{name}: expected finite floating-point Torch weights')
        model.load_state_dict(weights, strict=True)
        model.eval()
        if config.algorithm == 'alphazero':
            reference_player = metadata['reference_player']
            if type(reference_player) is not int or reference_player not in (1, 2):
                raise ValueError('Checkpoint reference player must be 1 or 2')
            simulations = config.max_simulations if config.max_simulations is not None else metadata['search']['max_simulations']
            if type(simulations) is not int or simulations < 1:
                raise ValueError('MCTS simulations must be a positive integer')
            adapter = Connect6MCTSAdapter(reference_player, model)
            search = MonteCarloTreeSearch(MCTSConfig(simulations), GameSimulator(), adapter)
            self.agent = SearchAgent(search)
        else:
            if config.algorithm in ('sarsa', 'sarsa_lambda', 'dqn'):
                strategy = EpsilonGreedy(epsilon=checkpoint['strategy']['epsilon'])
            elif config.algorithm == 'klent':
                strategy = KLENTSampling(
                    alpha=checkpoint['learner']['alpha'], beta=checkpoint['learner']['beta'],
                )
            else:
                strategy = PolicySampling()
            self.agent = GameAgent(model, strategy)
        self._lock = Lock()

    def metadata(self) -> dict:
        return {
            'id': self.config.id, 'name': self.config.name, 'input': 'computer',
            'route': f'/api/move/{self.config.id}', 'board_sizes': self.config.board_sizes,
            'method': METHOD_NAMES[self.config.algorithm], 'network': self.network,
        }

    def suggest(self, board: list[list[int]], current_player: int, *, mode: ActMode = "evaluate") -> int | None:
        if mode not in ("collect", "evaluate"):
            raise ValueError(f"Unknown action mode: {mode!r}")
        array = np.asarray(board, dtype=np.int8)
        state = GameState(np.where(array == -1, 2, array))
        if state.is_terminal():
            return None
        player = 1 if current_player == 1 else 2
        if player != state.get_player_index():
            raise ValueError('Requested player does not match the board turn')
        with self._lock:
            decision = self.agent.act(state, mode=mode)
        return decision.action_taken.flattened_index()


def load_methods(config_dir: Path) -> dict[str, ModelMethod]:
    if not config_dir.is_dir():
        raise ValueError(f'Route config directory does not exist: {config_dir}')
    methods = {}
    for path in sorted([*config_dir.glob('*.yaml'), *config_dir.glob('*.yml')]):
        try:
            config = RouteConfig.model_validate(yaml.safe_load(path.read_text(encoding='utf-8')))
            if config.id in ('human', 'random', 'tactical') or config.id in methods:
                raise ValueError(f'Duplicate or reserved method id: {config.id}')
            methods[config.id] = ModelMethod(config)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, yaml.YAMLError) as error:
            print(f'Cannot load route config {path}: {error}')
    return methods


def builtin_methods() -> list[dict]:
    sizes = list(range(1, MAX_BOARD_SIZE + 1))
    return [
        {'id': 'human', 'name': 'Human', 'input': 'human', 'board_sizes': sizes,
         'method': 'Human', 'network': None},
        {'id': 'random', 'name': 'Random', 'input': 'computer',
         'route': '/api/move/random', 'board_sizes': sizes, 'method': 'Random', 'network': None},
        {'id': 'tactical', 'name': 'Tactical', 'input': 'computer',
         'route': '/api/move/tactical', 'board_sizes': sizes, 'method': 'Tactical', 'network': None},
    ]
