"""
Utility functions for the DL Playground.
Includes gradient checking, accuracy computation, and visualization helpers.
"""

import numpy as np
from typing import Tuple, List, Dict, Any, Optional
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D


def compute_accuracy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Compute classification accuracy.
    
    Args:
        y_pred: Predicted probabilities of shape (N, 1)
        y_true: True labels of shape (N, 1)
        
    Returns:
        Accuracy value between 0 and 1
    """
    y_pred_binary = (y_pred > 0.5).astype(int)
    return np.mean(y_pred_binary == y_true)


def compute_gradient_norms(gradients: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Compute L2 norms of gradients.
    
    Args:
        gradients: Dictionary containing gradients
        
    Returns:
        Dictionary containing gradient norms
    """
    norms = {}
    for key, grad in gradients.items():
        norms[f"{key}_norm"] = float(np.linalg.norm(grad))
    return norms


def numerical_gradient_check(model, X: np.ndarray, y: np.ndarray, 
                           param_name: str, param_idx: Tuple[int, ...], 
                           epsilon: float = 1e-7) -> float:
    """
    Check gradient using finite differences.
    
    Args:
        model: MLP model instance
        X: Input data
        y: True labels
        param_name: Parameter name ('W1', 'b1', 'W2', 'b2')
        param_idx: Parameter index tuple
        epsilon: Finite difference step size
        
    Returns:
        Relative error between analytical and numerical gradients
    """
    # Get current parameter value
    params = model.get_parameters()
    param = params[param_name].copy()
    original_value = param[param_idx]
    
    # Compute analytical gradient
    y_pred = model.forward(X)
    gradients = model.backward(y)
    
    if param_name == 'W1':
        analytical_grad = gradients['dW1'][param_idx]
    elif param_name == 'b1':
        analytical_grad = gradients['db1'][param_idx]
    elif param_name == 'W2':
        analytical_grad = gradients['dW2'][param_idx]
    elif param_name == 'b2':
        analytical_grad = gradients['db2'][param_idx]
    else:
        raise ValueError(f"Unknown parameter: {param_name}")
    
    # Compute numerical gradient (central difference)
    param[param_idx] = original_value + epsilon
    # Update model parameters
    if param_name == 'W1':
        model.W1 = param
    elif param_name == 'b1':
        model.b1 = param
    elif param_name == 'W2':
        model.W2 = param
    elif param_name == 'b2':
        model.b2 = param
    
    loss_plus = model.compute_loss(X, y)
    
    param[param_idx] = original_value - epsilon
    # Update model parameters
    if param_name == 'W1':
        model.W1 = param
    elif param_name == 'b1':
        model.b1 = param
    elif param_name == 'W2':
        model.W2 = param
    elif param_name == 'b2':
        model.b2 = param
    
    loss_minus = model.compute_loss(X, y)
    
    numerical_grad = (loss_plus - loss_minus) / (2 * epsilon)
    
    # Restore original value
    param[param_idx] = original_value
    if param_name == 'W1':
        model.W1 = param
    elif param_name == 'b1':
        model.b1 = param
    elif param_name == 'W2':
        model.W2 = param
    elif param_name == 'b2':
        model.b2 = param
    
    # Compute relative error
    if abs(analytical_grad) < 1e-10 and abs(numerical_grad) < 1e-10:
        return 0.0
    
    relative_error = abs(analytical_grad - numerical_grad) / max(abs(analytical_grad), abs(numerical_grad))
    return float(relative_error)


def create_meshgrid(x_range: Tuple[float, float], y_range: Tuple[float, float], 
                   resolution: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create meshgrid for decision boundary visualization.
    
    Args:
        x_range: X coordinate range (min, max)
        y_range: Y coordinate range (min, max)
        resolution: Grid resolution
        
    Returns:
        X_grid, Y_grid arrays
    """
    x_min, x_max = x_range
    y_min, y_max = y_range
    
    x = np.linspace(x_min, x_max, resolution)
    y = np.linspace(y_min, y_max, resolution)
    
    X_grid, Y_grid = np.meshgrid(x, y)
    return X_grid, Y_grid


def compute_decision_boundary(model, X_grid: np.ndarray, Y_grid: np.ndarray) -> np.ndarray:
    """
    Compute decision boundary probabilities.
    
    Args:
        model: MLP model instance
        X_grid: X grid coordinates
        Y_grid: Y grid coordinates
        
    Returns:
        Probability grid
    """
    # Flatten grids and create input array
    grid_points = np.column_stack([X_grid.ravel(), Y_grid.ravel()])
    
    # Get predictions
    probabilities = model.predict_proba(grid_points)
    
    # Reshape to grid shape
    return probabilities.reshape(X_grid.shape)


def compute_gradient_field(model, X: np.ndarray, y: np.ndarray, 
                          n_points: int = 20) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute gradient field for visualization.
    
    Args:
        model: MLP model instance
        X: Input data
        y: True labels
        n_points: Number of points to sample for gradient field
        
    Returns:
        x_coords, y_coords, dx, dy arrays
    """
    # Sample points for gradient field
    if len(X) > n_points:
        indices = np.random.choice(len(X), n_points, replace=False)
        X_sample = X[indices]
        y_sample = y[indices]
    else:
        X_sample = X
        y_sample = y
    
    # Compute gradients
    y_pred = model.forward(X_sample)
    gradients = model.backward(y_sample)
    
    # Compute input gradients using finite differences
    epsilon = 1e-5
    dx = np.zeros_like(X_sample[:, 0])
    dy = np.zeros_like(X_sample[:, 1])
    
    for i in range(len(X_sample)):
        # X gradient
        X_plus = X_sample.copy()
        X_plus[i, 0] += epsilon
        loss_plus = model.compute_loss(X_plus, y_sample)
        
        X_minus = X_sample.copy()
        X_minus[i, 0] -= epsilon
        loss_minus = model.compute_loss(X_minus, y_sample)
        
        dx[i] = (loss_plus - loss_minus) / (2 * epsilon)
        
        # Y gradient
        X_plus = X_sample.copy()
        X_plus[i, 1] += epsilon
        loss_plus = model.compute_loss(X_plus, y_sample)
        
        X_minus = X_sample.copy()
        X_minus[i, 1] -= epsilon
        loss_minus = model.compute_loss(X_minus, y_sample)
        
        dy[i] = (loss_plus - loss_minus) / (2 * epsilon)
    
    return X_sample[:, 0], X_sample[:, 1], dx, dy


def normalize_data(X: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Normalize data to zero mean and unit variance.
    
    Args:
        X: Input data
        
    Returns:
        Normalized data and normalization parameters
    """
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std == 0, 1, std)  # Avoid division by zero
    
    X_normalized = (X - mean) / std
    
    params = {
        'mean': mean,
        'std': std
    }
    
    return X_normalized, params


def denormalize_data(X_normalized: np.ndarray, params: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Denormalize data using stored parameters.
    
    Args:
        X_normalized: Normalized data
        params: Normalization parameters
        
    Returns:
        Denormalized data
    """
    return X_normalized * params['std'] + params['mean']


def create_activation_landscape(model, x_range: Tuple[float, float], 
                               y_range: Tuple[float, float], 
                               resolution: int = 50) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create activation landscape for hidden layer visualization.
    
    Args:
        model: MLP model instance
        x_range: X coordinate range
        y_range: Y coordinate range
        resolution: Grid resolution
        
    Returns:
        X_grid, Y_grid, activation_grid arrays
    """
    X_grid, Y_grid = create_meshgrid(x_range, y_range, resolution)
    
    # Flatten grids and create input array
    grid_points = np.column_stack([X_grid.ravel(), Y_grid.ravel()])
    
    # Get hidden layer activations
    activations = model.get_activation_landscape(grid_points)
    
    # Reshape to grid shape (use first hidden unit)
    activation_grid = activations[:, 0].reshape(X_grid.shape)
    
    return X_grid, Y_grid, activation_grid


def compute_learning_curves(losses: List[float], accuracies: List[float]) -> Dict[str, List[float]]:
    """
    Compute smoothed learning curves.
    
    Args:
        losses: List of loss values
        accuracies: List of accuracy values
        
    Returns:
        Dictionary containing smoothed curves
    """
    if len(losses) < 2:
        return {'losses': losses, 'accuracies': accuracies}
    
    # Simple moving average with window size 5
    window_size = min(5, len(losses) // 2)
    
    def smooth_curve(values):
        if len(values) < window_size:
            return values
        
        smoothed = []
        for i in range(len(values)):
            start_idx = max(0, i - window_size + 1)
            end_idx = i + 1
            smoothed.append(np.mean(values[start_idx:end_idx]))
        
        return smoothed
    
    return {
        'losses': smooth_curve(losses),
        'accuracies': smooth_curve(accuracies)
    }


def format_number(value: float, precision: int = 4) -> str:
    """
    Format number for display.
    
    Args:
        value: Number to format
        precision: Decimal precision
        
    Returns:
        Formatted string
    """
    if abs(value) < 1e-10:
        return "0"
    elif abs(value) < 1e-3:
        return f"{value:.2e}"
    else:
        return f"{value:.{precision}f}"


def get_color_for_class(class_label: int) -> str:
    """
    Get color for class label.
    
    Args:
        class_label: Class label (0 or 1)
        
    Returns:
        Color string
    """
    return 'red' if class_label == 1 else 'blue'


def get_marker_for_class(class_label: int) -> str:
    """
    Get marker for class label.
    
    Args:
        class_label: Class label (0 or 1)
        
    Returns:
        Marker string
    """
    return 'o' if class_label == 1 else 's'
