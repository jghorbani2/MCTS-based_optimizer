#!/usr/bin/env python3
"""
Example Usage of Monte Carlo Tree Search for Optimization

This script demonstrates how to use the MCTS implementation for:
1. Simple function optimization
2. Parameter calibration with synthetic data
3. Multi-dimensional optimization problems
"""

import numpy as np
import matplotlib.pyplot as plt
from monte_carlo_tree_search import (
    MonteCarloTreeSearch,
    OptimizationProblem,
    create_gaussian_action_space,
    create_uniform_action_space
)


def example_1_simple_optimization():
    """
    Example 1: Optimize a simple quadratic function
    f(x, y) = (x-2)² + (y-3)²
    Optimal solution: x=2, y=3, f=0
    """
    print("\n" + "="*50)
    print("Example 1: Simple Quadratic Optimization")
    print("="*50)

    def quadratic_function(params):
        """Quadratic function to minimize: (x-2)² + (y-3)²"""
        x, y = params
        return -((x - 2)**2 + (y - 3)**2)  # Negative for maximization

    # Create action space with Gaussian perturbations
    action_space = create_gaussian_action_space(
        num_dimensions=2,
        std_dev=0.5,
        num_actions=20
    )

    # State transition function
    def apply_action(current_params, action):
        return np.array(current_params) + np.array(action)

    # Initial guess (far from optimal)
    initial_params = [5.0, 5.0]

    # Create MCTS instance
    mcts = MonteCarloTreeSearch(
        action_space=action_space,
        simulation_function=quadratic_function,
        state_transition_function=apply_action,
        exploration_weight=1.0
    )

    print(f"Initial parameters: {initial_params}")
    print(f"Initial value: {quadratic_function(initial_params):.3f}")

    # Run optimization
    best_action, best_value = mcts.search(initial_params, num_simulations=1000)

    # Calculate final parameters
    final_params = [initial_params[i] + best_action[i] for i in range(len(initial_params))]
    actual_value = quadratic_function(final_params)

    print(f"Best action: {best_action}")
    print(f"Final parameters: {final_params}")
    print(".3f")
    print(".3f")
    print(".3f")


def example_2_parameter_calibration():
    """
    Example 2: Parameter calibration using synthetic data
    Model: y = a*x² + b*x + c
    True parameters: a=1, b=2, c=3
    """
    print("\n" + "="*50)
    print("Example 2: Parameter Calibration")
    print("="*50)

    # Generate synthetic data
    true_params = [1.0, 2.0, 3.0]  # a, b, c
    x_data = np.linspace(0, 5, 20)
    noise = np.random.normal(0, 0.1, len(x_data))
    y_data = true_params[0]*x_data**2 + true_params[1]*x_data + true_params[2] + noise

    print(f"True parameters: {true_params}")
    print(f"Generated {len(x_data)} data points")

    def model_function(x, params):
        """Quadratic model: y = a*x² + b*x + c"""
        a, b, c = params
        return a*x**2 + b*x + c

    def calibration_objective(params):
        """Calculate negative MSE for parameter set"""
        total_error = 0
        for x, y_observed in zip(x_data, y_data):
            y_predicted = model_function(x, params)
            total_error += (y_observed - y_predicted)**2
        return -total_error / len(x_data)  # Negative MSE

    # Create action space with small perturbations
    action_space = create_gaussian_action_space(
        num_dimensions=3,
        std_dev=0.1,
        num_actions=30
    )

    # State transition with bounds enforcement
    bounds = [(-5, 5), (-5, 5), (-5, 5)]  # Reasonable bounds for parameters

    def apply_action_bounded(current_params, action):
        new_params = np.array(current_params) + np.array(action)
        # Enforce bounds
        for i, (low, high) in enumerate(bounds):
            new_params[i] = np.clip(new_params[i], low, high)
        return new_params.tolist()

    # Initial guess
    initial_params = [0.0, 0.0, 0.0]

    # Create MCTS instance
    mcts = MonteCarloTreeSearch(
        action_space=action_space,
        simulation_function=calibration_objective,
        state_transition_function=apply_action_bounded,
        exploration_weight=1.5  # Higher exploration
    )

    print(f"Initial parameters: {initial_params}")
    print(".3f")

    # Run calibration
    best_action, best_value = mcts.search(initial_params, num_simulations=2000)

    # Calculate final parameters
    final_params = [initial_params[i] + best_action[i] for i in range(len(initial_params))]
    final_mse = -calibration_objective(final_params)

    print(f"Best action: {best_action}")
    print(f"Calibrated parameters: {final_params}")
    print(".3f")
    print(f"Parameter errors: {[abs(true - est) for true, est in zip(true_params, final_params)]}")


class RosenbrockOptimization(OptimizationProblem):
    """
    Example 3: Optimize Rosenbrock function using the OptimizationProblem framework
    f(x, y) = (a-x)² + b(y-x²)²
    Optimal solution: x=a, y=a², f=0
    """

    def __init__(self, a=1, b=100):
        self.a = a
        self.b = b

    def get_action_space(self):
        """Create action space with uniform perturbations"""
        return create_uniform_action_space(
            num_dimensions=2,
            bounds=[(-0.2, 0.2), (-0.2, 0.2)],  # Small perturbations
            num_actions=25
        )

    def apply_action(self, current_params, action):
        """Apply action to current parameters"""
        return [current_params[i] + action[i] for i in range(len(current_params))]

    def simulate(self, params):
        """Evaluate Rosenbrock function (negative for maximization)"""
        x, y = params
        return -(self.a - x)**2 - self.b*(y - x**2)**2

    def rosenbrock_value(self, params):
        """Calculate actual Rosenbrock value (for display)"""
        x, y = params
        return (self.a - x)**2 + self.b*(y - x**2)**2


def example_3_rosenbrock_optimization():
    """Example 3: Rosenbrock function optimization using OptimizationProblem class"""
    print("\n" + "="*50)
    print("Example 3: Rosenbrock Function Optimization")
    print("="*50)

    problem = RosenbrockOptimization(a=1, b=100)

    # Initial point (far from optimum)
    initial_params = [-1.0, -1.0]

    print(f"Initial parameters: {initial_params}")
    print(".3f")

    # Solve using MCTS
    best_params, best_value = problem.solve_with_mcts(
        initial_state=initial_params,
        num_simulations=3000,
        exploration_weight=2.0  # Higher exploration for difficult problem
    )

    final_value = problem.rosenbrock_value(best_params)

    print(f"Optimized parameters: {best_params}")
    print(".3f")
    print(".3f")
    print(f"Distance to optimum: {np.sqrt((best_params[0]-1)**2 + (best_params[1]-1)**2):.3f}")


def plot_optimization_progress():
    """
    Example 4: Visualize optimization progress
    """
    print("\n" + "="*50)
    print("Example 4: Optimization Progress Visualization")
    print("="*50)

    # Simple 1D function: f(x) = x² - 4x + 4 = (x-2)²
    def simple_function(x):
        return -(x - 2)**2  # Negative for maximization

    # Track progress
    current_x = 0.0  # Start far from optimum
    history = [current_x]

    action_space = create_gaussian_action_space(1, 0.3, 10)

    def apply_action_1d(current, action):
        return [current[0] + action[0]]

    mcts = MonteCarloTreeSearch(
        action_space=action_space,
        simulation_function=lambda x: simple_function(x[0]),
        state_transition_function=apply_action_1d,
        exploration_weight=1.0
    )

    print("Running optimization with progress tracking...")
    for i in range(10):
        best_action, _ = mcts.search([current_x], 100)
        current_x += best_action[0]
        history.append(current_x)
        print(".3f")

    # Create visualization
    x_range = np.linspace(-1, 5, 100)
    y_range = [simple_function([x]) for x in x_range]

    plt.figure(figsize=(10, 6))
    plt.plot(x_range, y_range, 'b-', label='Objective Function')
    plt.plot(history, [simple_function([x]) for x in history], 'r.-', label='Optimization Path')
    plt.plot(history[0], simple_function([history[0]]), 'go', label='Start')
    plt.plot(history[-1], simple_function([history[-1]]), 'ro', label='End')
    plt.axvline(x=2, color='g', linestyle='--', alpha=0.7, label='Optimum')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.title('MCTS Optimization Progress')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('optimization_progress.png', dpi=150, bbox_inches='tight')
    print("Progress plot saved as 'optimization_progress.png'")


if __name__ == "__main__":
    print("Monte Carlo Tree Search - Optimization Examples")
    print("="*60)

    # Run all examples
    example_1_simple_optimization()
    example_2_parameter_calibration()
    example_3_rosenbrock_optimization()

    # Only run visualization if matplotlib is available
    try:
        plot_optimization_progress()
    except ImportError:
        print("\nMatplotlib not available - skipping visualization example")
        print("Install matplotlib to see optimization progress plots")

    print("\n" + "="*60)
    print("All examples completed!")
    print("Check the generated plot file for visualization.")
