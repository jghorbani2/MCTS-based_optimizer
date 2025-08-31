# Monte Carlo Tree Search (MCTS) Implementation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)

A flexible and extensible Monte Carlo Tree Search implementation for optimization and decision-making problems. This library provides a generic framework that can be adapted to various domains including parameter calibration, game playing, reinforcement learning, and general optimization tasks.

## Features

- **Generic Framework**: Adaptable to various optimization and decision-making problems
- **Modular Design**: Clean separation of concerns with extensible components
- **Well-Documented**: Comprehensive docstrings and usage examples
- **Type Hints**: Full type annotation support for better IDE integration
- **Abstract Base Classes**: Easy-to-extend framework for custom problems
- **Built-in Examples**: Ready-to-use examples for common optimization problems

## Installation

### Option 1: Clone the Repository

```bash
git clone https://github.com/yourusername/monte-carlo-tree-search.git
cd monte-carlo-tree-search
```

### Option 2: Direct Download

Download the `monte_carlo_tree_search.py` file and place it in your project directory.

### Dependencies

```bash
pip install numpy
```

The implementation requires only NumPy for numerical operations.

## Quick Start

Here's a simple example of using MCTS for function optimization:

```python
import numpy as np
from monte_carlo_tree_search import MonteCarloTreeSearch, create_gaussian_action_space

# Define the function to optimize (we want to maximize this)
def objective_function(params):
    x, y = params
    return -((x - 2)**2 + (y - 3)**2)  # Negative quadratic function

# Create action space (small perturbations around current solution)
action_space = create_gaussian_action_space(
    num_dimensions=2,
    std_dev=0.5,
    num_actions=20
)

# Define how actions modify the current state
def state_transition(current_params, action):
    return np.array(current_params) + np.array(action)

# Initial guess
initial_params = [0.0, 0.0]

# Create MCTS instance
mcts = MonteCarloTreeSearch(
    action_space=action_space,
    simulation_function=objective_function,
    state_transition_function=state_transition,
    exploration_weight=1.0
)

# Run optimization
best_action, best_value = mcts.search(initial_params, num_simulations=1000)

print(f"Best parameters: {initial_params}")
print(f"Best value: {best_value:.3f}")
print(f"Optimal solution found at: {[initial_params[i] + best_action[i] for i in range(len(initial_params))]}")
```

## Advanced Usage

### Custom Optimization Problem

For more complex problems, extend the `OptimizationProblem` abstract base class:

```python
from monte_carlo_tree_search import OptimizationProblem
import numpy as np

class ParameterCalibration(OptimizationProblem):
    def __init__(self, parameter_bounds, observed_data):
        self.parameter_bounds = parameter_bounds
        self.observed_data = observed_data

    def get_action_space(self):
        # Define possible parameter adjustments
        return create_uniform_action_space(
            num_dimensions=len(self.parameter_bounds),
            bounds=[(-0.1, 0.1) for _ in self.parameter_bounds],  # Small adjustments
            num_actions=50
        )

    def apply_action(self, current_params, action):
        # Apply action and enforce bounds
        new_params = np.array(current_params) + np.array(action)
        bounded_params = np.clip(
            new_params,
            [low for low, high in self.parameter_bounds],
            [high for low, high in self.parameter_bounds]
        )
        return bounded_params.tolist()

    def simulate(self, params):
        # Calculate fitness/error for the given parameters
        total_error = 0
        for x, y_observed in self.observed_data:
            y_predicted = self.model_function(x, params)
            total_error += (y_observed - y_predicted) ** 2
        return -total_error  # Negative because MCTS maximizes

    def model_function(self, x, params):
        # Your model implementation here
        return params[0] * x + params[1]  # Example: linear model

# Usage
bounds = [(0, 10), (0, 10)]  # Parameter bounds
data = [(1, 2), (2, 4), (3, 6)]  # Example data

problem = ParameterCalibration(bounds, data)
best_params, best_fitness = problem.solve_with_mcts(
    initial_state=[1.0, 1.0],  # Initial guess
    num_simulations=2000,
    exploration_weight=1.5
)
```

## API Reference

### MonteCarloTreeSearch

The main MCTS implementation class.

#### Constructor Parameters

- `action_space`: List of possible actions
- `simulation_function`: Function that evaluates a state (should return a reward/value)
- `state_transition_function`: Function that applies an action to a state
- `exploration_weight`: Weight for exploration vs exploitation (default: 1.0)

#### Methods

- `search(initial_state, num_simulations)`: Run MCTS and return best action and value

### MCTSNode

Represents a node in the search tree.

#### Key Methods

- `select_child(exploration_weight)`: Select best child using UCB1
- `expand(action_space, state_transition_func)`: Expand node with new child
- `update(value)`: Update node statistics

### Utility Functions

- `create_gaussian_action_space(num_dimensions, std_dev, num_actions)`: Create Gaussian perturbation actions
- `create_uniform_action_space(num_dimensions, bounds, num_actions)`: Create uniform random actions

## Algorithm Overview

Monte Carlo Tree Search works in four phases:

1. **Selection**: Traverse the tree from root to leaf using UCB1 formula
2. **Expansion**: Add new child nodes for unexplored actions
3. **Simulation**: Simulate random playout from the new node
4. **Backpropagation**: Update statistics along the path back to root

The UCB1 formula balances exploration and exploitation:
```
UCB1 = average_reward + exploration_weight * sqrt(ln(parent_visits) / child_visits)
```

## Applications

This MCTS implementation can be used for:

- **Parameter Optimization**: Calibrate model parameters against experimental data
- **Function Optimization**: Find optimal solutions for complex functions
- **Game Playing**: Implement game AI (e.g., Go, Chess)
- **Reinforcement Learning**: Policy optimization
- **Engineering Design**: Optimize design parameters with constraints
- **Hyperparameter Tuning**: Optimize machine learning hyperparameters

## Performance Tips

1. **Action Space Design**: Choose action spaces that allow efficient exploration
2. **Simulation Budget**: More simulations generally lead to better results
3. **Exploration Weight**: Higher values encourage more exploration
4. **State Representation**: Choose compact, informative state representations
5. **Parallelization**: Consider running multiple MCTS instances in parallel

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this implementation in your research, please cite:

```bibtex
@misc{mcts-implementation,
  title={Monte Carlo Tree Search Implementation},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/monte-carlo-tree-search}
}
```

## Contact

For questions or suggestions, please open an issue on GitHub or contact the maintainer.
