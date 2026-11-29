# builtin

# external

# internal
from src.rl.elements import Action,  State
from src.rl.environment import Simulator
from src.rl.plan.mcts.config import MCTSConfig
from src.rl.plan.mcts.adapter import MCTSAdapter
from src.rl.plan.mcts.result import MCTSResult
from src.rl.plan.mcts.tree.node import MonteCarloNode


class MonteCarloTree:
    
    def __init__(self, config: MCTSConfig, simulator: Simulator, evaluator: MCTSAdapter, root_state: State):
        self.max_simulations: int = config.max_simulations
        self.root_state: State = root_state
        self.simulator: Simulator = simulator
        self.evaluator: MCTSAdapter = evaluator
        
        evaluation = evaluator.evaluate(root_state)
        
        self.root_node = MonteCarloNode(root_state, evaluation.priors)
        self.nodes: dict[str, MonteCarloNode] = { self.root_node.get_id(): self.root_node }
    
    def search(self) -> MCTSResult:
        for _ in range(self.max_simulations):
            self.run_simulation()
        
        return MCTSResult(
            self.root_state, 
            self.root_node.get_best_action(), 
            self.root_node.get_action_probabilities(),
            self.root_node.get_action_visit_counts(),
        )
    
    def run_simulation(self):
        path: list[tuple[str, Action]] = []
        value: float | None = None
        state = self.root_state
        node = self.root_node
        
        while True:
            sign = self.evaluator.get_selection_sign(state)
            action = node.decide_PUCT(sign)
            path.append((node.get_id(), action))
            step_result = self.simulator.transition(state, action)
            
            if step_result.terminated: 
                value = self.evaluator.process_reward(step_result.reward)
                break
            
            next_state = step_result.next_state
            
            if step_result.truncated:
                value = self.evaluator.evaluate(next_state).value
                break
             
            if next_state.get_state_key() not in self.nodes:
                evaluation = self.evaluator.evaluate(next_state)
                new_node = MonteCarloNode(next_state, evaluation.priors)
                value = evaluation.value
                self.nodes[new_node.get_id()] = new_node
                break
            else:
                state = next_state
                node = self.nodes[next_state.get_state_key()]
        
        self.backup_value(path, value)
    
    def backup_value(self, path: list[tuple[str, Action]], value: float | None):
        if value is None:
            print("Tried backing up value of None in MCTS, skipping update...")
            return
    
        for (node_id, action) in path:
            self.nodes[node_id].record(action, value)