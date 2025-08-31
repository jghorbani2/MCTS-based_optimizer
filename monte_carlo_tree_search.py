"""
Monte Carlo Tree Search (MCTS) Implementation
=============================================

A flexible and extensible Monte Carlo Tree Search implementation for optimization
and decision-making problems. This implementation provides a generic framework
that can be adapted to various domains including parameter calibration,
game playing, and optimization tasks.

Author: Javad Ghorbani
License: MIT
Version: 1.0.0
"""

import math
import numpy as np
from typing import Any, Dict, List, Optional, Tuple, Callable, Union
from abc import ABC, abstractmethod


class MCTSNode:
    """
    A node in the Monte Carlo Tree Search.

    Each node represents a state in the search space and maintains statistics
    about the outcomes of simulations passing through it.
    """

    def __init__(self, state: Any, parent: Optional['MCTSNode'] = None, action: Any = None):
        """
        Initialize an MCTS node.

        Args:
            state: The state represented by this node
            parent: Parent node in the search tree
            action: Action that led to this node from its parent
        """
        self.state = state
        self.parent = parent
        self.action = action
        self.children: List['MCTSNode'] = []
        self.visits = 0
        self.total_value = 0.0

    def is_leaf(self) -> bool:
        """Check if this node is a leaf node (has no children)."""
        return len(self.children) == 0

    def is_fully_expanded(self, action_space: List[Any]) -> bool:
        """Check if all possible actions from this node have been explored."""
        return len(self.children) == len(action_space)

    def select_child(self, exploration_weight: float = 1.0) -> 'MCTSNode':
        """
        Select the best child node using UCB1 formula.

        Args:
            exploration_weight: Weight for exploration vs exploitation trade-off

        Returns:
            The selected child node
        """
        if not self.children:
            raise ValueError("Cannot select child from node with no children")

        best_score = float('-inf')
        best_child = None

        for child in self.children:
            if child.visits == 0:
                # Prioritize unvisited nodes
                score = float('inf')
            else:
                # UCB1 formula: exploitation + exploration
                exploit = child.total_value / child.visits
                explore = exploration_weight * math.sqrt(math.log(self.visits) / child.visits)
                score = exploit + explore

            if score > best_score:
                best_score = score
                best_child = child

        return best_child

    def expand(self, action_space: List[Any], state_transition_func: Callable) -> 'MCTSNode':
        """
        Expand this node by creating children for unexplored actions.

        Args:
            action_space: List of possible actions
            state_transition_func: Function to compute next state from current state and action

        Returns:
            A newly expanded child node
        """
        unexplored_actions = []
        explored_actions = {child.action for child in self.children}

        for action in action_space:
            if action not in explored_actions:
                unexplored_actions.append(action)

        if not unexplored_actions:
            raise ValueError("Cannot expand node that is already fully expanded")

        # Select a random unexplored action
        action = np.random.choice(unexplored_actions)
        new_state = state_transition_func(self.state, action)
        new_node = MCTSNode(new_state, parent=self, action=action)
        self.children.append(new_node)

        return new_node

    def update(self, value: float):
        """
        Update node statistics with the result of a simulation.

        Args:
            value: The value/reward from the simulation
        """
        self.visits += 1
        self.total_value += value

    def best_child(self) -> Optional['MCTSNode']:
        """
        Get the child with the highest average value.

        Returns:
            The best child node, or None if no children exist
        """
        if not self.children:
            return None

        best_avg_value = float('-inf')
        best_child = None

        for child in self.children:
            if child.visits > 0:
                avg_value = child.total_value / child.visits
                if avg_value > best_avg_value:
                    best_avg_value = avg_value
                    best_child = child

        return best_child

    def get_best_action(self) -> Any:
        """
        Get the action leading to the best child.

        Returns:
            The best action, or None if no children exist
        """
        best_child = self.best_child()
        return best_child.action if best_child else None


class MonteCarloTreeSearch:
    """
    Monte Carlo Tree Search implementation.

    This class provides the main MCTS algorithm that can be used for various
    optimization and decision-making problems.
    """

    def __init__(self,
                 action_space: List[Any],
                 simulation_function: Callable,
                 state_transition_function: Callable,
                 exploration_weight: float = 1.0):
        """
        Initialize the MCTS algorithm.

        Args:
            action_space: List of possible actions
            simulation_function: Function that simulates a rollout from a state
            state_transition_function: Function that applies an action to a state
            exploration_weight: Weight for exploration in UCB1 formula
        """
        self.action_space = action_space
        self.simulation_function = simulation_function
        self.state_transition_function = state_transition_function
        self.exploration_weight = exploration_weight

    def simulate(self, node: MCTSNode) -> float:
        """
        Run a simulation from the given node.

        Args:
            node: The node to simulate from

        Returns:
            The value/reward from the simulation
        """
        return self.simulation_function(node.state)

    def search(self, initial_state: Any, num_simulations: int) -> Tuple[Any, float]:
        """
        Run the MCTS algorithm for a specified number of simulations.

        Args:
            initial_state: The initial state to start the search from
            num_simulations: Number of simulations to run

        Returns:
            Tuple of (best_action, best_value)
        """
        root = MCTSNode(initial_state)

        for simulation_num in range(num_simulations):
            # Selection phase: traverse tree to find leaf node
            node = root
            path = [node]

            while not node.is_leaf() and node.is_fully_expanded(self.action_space):
                node = node.select_child(self.exploration_weight)
                path.append(node)

            # Expansion phase: expand if node is not terminal
            if not node.is_fully_expanded(self.action_space):
                try:
                    node = node.expand(self.action_space, self.state_transition_function)
                    path.append(node)
                except ValueError:
                    # Node is fully expanded, use existing child
                    pass

            # Simulation phase: simulate from the selected node
            value = self.simulate(node)

            # Backpropagation phase: update all nodes in the path
            for node_in_path in reversed(path):
                node_in_path.update(value)

        # Return the best action from root
        best_action = root.get_best_action()
        best_value = root.best_child().total_value / root.best_child().visits if root.best_child() else 0.0

        return best_action, best_value


class OptimizationProblem(ABC):
    """
    Abstract base class for optimization problems that can be solved with MCTS.

    This provides a template for adapting MCTS to specific optimization domains.
    """

    @abstractmethod
    def get_action_space(self) -> List[Any]:
        """Return the space of possible actions."""
        pass

    @abstractmethod
    def apply_action(self, state: Any, action: Any) -> Any:
        """Apply an action to a state and return the new state."""
        pass

    @abstractmethod
    def simulate(self, state: Any) -> float:
        """Simulate/evaluate a state and return its value/reward."""
        pass

    def solve_with_mcts(self,
                       initial_state: Any,
                       num_simulations: int,
                       exploration_weight: float = 1.0) -> Tuple[Any, float]:
        """
        Solve the optimization problem using MCTS.

        Args:
            initial_state: Initial state for the search
            num_simulations: Number of MCTS simulations to run
            exploration_weight: Exploration parameter for MCTS

        Returns:
            Tuple of (best_solution, best_value)
        """
        mcts = MonteCarloTreeSearch(
            action_space=self.get_action_space(),
            simulation_function=self.simulate,
            state_transition_function=self.apply_action,
            exploration_weight=exploration_weight
        )

        return mcts.search(initial_state, num_simulations)


# Example usage and utility functions
def create_gaussian_action_space(num_dimensions: int,
                                std_dev: float = 0.1,
                                num_actions: int = 10) -> List[np.ndarray]:
    """
    Create an action space with Gaussian perturbations.

    Args:
        num_dimensions: Number of dimensions/parameters
        std_dev: Standard deviation for perturbations
        num_actions: Number of actions to generate

    Returns:
        List of action vectors
    """
    actions = []
    for _ in range(num_actions):
        action = np.random.normal(0, std_dev, num_dimensions)
        actions.append(action)
    return actions


def create_uniform_action_space(num_dimensions: int,
                               bounds: List[Tuple[float, float]],
                               num_actions: int = 10) -> List[np.ndarray]:
    """
    Create an action space with uniform random perturbations.

    Args:
        num_dimensions: Number of dimensions/parameters
        bounds: List of (min, max) bounds for each dimension
        num_actions: Number of actions to generate

    Returns:
        List of action vectors
    """
    actions = []
    for _ in range(num_actions):
        action = np.array([np.random.uniform(low, high) for low, high in bounds])
        actions.append(action)
    return actions


if __name__ == "__main__":
    # Example: Simple quadratic optimization
    print("Monte Carlo Tree Search Implementation")
    print("=====================================")

    # Define a simple quadratic function to optimize: f(x) = (x-2)^2 + (y-3)^2
    def quadratic_function(params):
        x, y = params
        return -((x - 2)**2 + (y - 3)**2)  # Negative because MCTS maximizes

    # Create action space (small perturbations)
    action_space = create_gaussian_action_space(num_dimensions=2, std_dev=0.5, num_actions=20)

    # State transition function
    def apply_action_to_params(params, action):
        return np.array(params) + np.array(action)

    # Initial state
    initial_params = [0.0, 0.0]

    # Create MCTS instance
    mcts = MonteCarloTreeSearch(
        action_space=action_space,
        simulation_function=quadratic_function,
        state_transition_function=apply_action_to_params,
        exploration_weight=1.0
    )

    # Run search
    print("Running MCTS optimization...")
    best_action, best_value = mcts.search(initial_params, num_simulations=1000)

    print("Optimization Results:")
    print(f"Best parameters: {initial_params}")
    print(".3f")
    print(".3f")