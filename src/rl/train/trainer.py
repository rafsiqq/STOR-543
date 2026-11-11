# builtin
from abc import ABC, abstractmethod
import os

# external
from tqdm import tqdm

# internal
from src.rl.train.history import StepHistory
from src.rl.log import Logger
from src.rl.environment import EpisodicRLEnvironment
from src.rl.elements import State, Action, Reward
from src.rl.agent import Agent


class EpisodicTrainer(ABC):
    def __init__(self, save_path: str):
        self._environment: EpisodicRLEnvironment | None = None
        self._agent: Agent | None = None
        
        self._save_path = save_path
        self._logger = Logger.get_instance(save_dir=os.path.join(self._save_path, "logs"))
        
        self._setup_environment()
        self._setup_agent()
    
    @abstractmethod
    def _setup_environment(self):
        pass
    
    @abstractmethod
    def _setup_agent(self):
        pass
    
    def run_train_episode(self):
        if self._environment is None or self._agent is None:
            raise RuntimeError("Cannot train when environment/agent/method is not set!")
        
        state = self._environment.reset()
        self._agent.reset()
        step_count = 0
        episode_rewards: dict[str, float] = {}
        
        self._before_episode()
        
        while not state.is_terminal():
            action = self._agent.decide_train(state)
        
            next_state, reward = self._environment.step(action)
            
            if next_state.is_terminal():
                self._update_terminal(
                    state=state,
                    action=action,
                    reward=reward,
                    next_state=next_state,
                    step=step_count,
                )
            else:
                self._update_nonterminal(
                    state=state,
                    action=action,
                    reward=reward,
                    next_state=next_state,
                    step=step_count,
                )
        
            for name, value in self._get_reward_metrics(state, action, reward).items():
                episode_rewards[name] = episode_rewards.get(name, 0.0) + value

            state = next_state
            step_count += 1
            
            self._after_step()
        
        for name, value in episode_rewards.items():
            self._logger.log_scalar(name, value, episode=self.train_episode)
        self._logger.log_scalar("episode_length", step_count, episode=self.train_episode)
        
        self._after_episode()
    
    def _before_episode(self):
        self._step_history: StepHistory = StepHistory()

    def _get_reward_metrics(self, state: State, action: Action, reward: Reward) -> dict[str, float]:
        return {"episode_reward": reward.get_reward_from(state, action)}
    
    def _update_terminal(
        self, 
        state: State, 
        action: Action, 
        reward: Reward,
        next_state: State,
        *,
        step: int,
    ):
        self._step_history.append_next(state, action, reward)
        self._step_history.append_terminal(next_state)
        self._train_history(self._step_history, step)
    
    def _update_nonterminal(
        self, 
        state: State, 
        action: Action, 
        reward: Reward,
        next_state: State,
        *,
        step: int,
    ):
        self._step_history.append_next(state, action, reward)
        self._train_history(self._step_history, step)

    def _train_history(self, history: StepHistory, timestep: int):
        for record in reversed(history.get_unprocessed_update_steps()):
            diagnostics = self._agent.improve(
                record.state, record.action, record.reward,
                record.next_state, record.next_action,
            )
            self._logger.log_dict(diagnostics, episode=self.train_episode, timestep=timestep)
            record.processed = True

    def _after_step(self):
        return
    
    def _after_episode(self):
        return
    
    def train_multiple(self, num_episodes: int):
        self.train_episode = 1
        
        for _ in tqdm(range(num_episodes)):
            self.run_train_episode()
            self.train_episode += 1
            
        self.save_results()
        
    def save_results(self):
        self._agent.save_parameters(f"{self._save_path}/parameters")
        
        self._logger.save_csv()
        self._logger.plot(rolling_window=5)
