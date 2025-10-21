"""
Plotting functions for the DL Playground UI.
All plots are separate matplotlib figures for better Streamlit integration.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
from typing import Tuple, List, Dict, Any, Optional
import streamlit as st

from dl_core.utils import (
    create_meshgrid, compute_decision_boundary, compute_gradient_field,
    create_activation_landscape, get_color_for_class, get_marker_for_class
)


def plot_decision_boundary(model, X_train: np.ndarray, y_train: np.ndarray,
                          X_test: np.ndarray, y_test: np.ndarray,
                          x_range: Tuple[float, float], y_range: Tuple[float, float],
                          resolution: int = 100, show_test: bool = True) -> plt.Figure:
    """
    Plot decision boundary with training and test data.
    
    Args:
        model: MLP model instance
        X_train: Training data
        y_train: Training labels
        X_test: Test data
        y_test: Test labels
        x_range: X coordinate range
        y_range: Y coordinate range
        resolution: Grid resolution
        show_test: Whether to show test data
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create meshgrid
    X_grid, Y_grid = create_meshgrid(x_range, y_range, resolution)
    
    # Compute decision boundary
    Z = compute_decision_boundary(model, X_grid, Y_grid)
    
    # Plot decision boundary
    contour = ax.contourf(X_grid, Y_grid, Z, levels=50, alpha=0.8, cmap='RdYlBu')
    ax.contour(X_grid, Y_grid, Z, levels=[0.5], colors='black', linewidths=2)
    
    # Plot training data
    for class_label in [0, 1]:
        mask = y_train.flatten() == class_label
        if np.any(mask):
            ax.scatter(X_train[mask, 0], X_train[mask, 1], 
                      c=get_color_for_class(class_label), 
                      marker=get_marker_for_class(class_label),
                      s=100, alpha=0.8, edgecolors='black', linewidth=1,
                      label=f'Class {class_label} (Train)')
    
    # Plot test data if requested
    if show_test and X_test is not None and len(X_test) > 0:
        for class_label in [0, 1]:
            mask = y_test.flatten() == class_label
            if np.any(mask):
                ax.scatter(X_test[mask, 0], X_test[mask, 1], 
                          c=get_color_for_class(class_label), 
                          marker=get_marker_for_class(class_label),
                          s=150, alpha=0.6, edgecolors='black', linewidth=2,
                          label=f'Class {class_label} (Test)')
    
    ax.set_xlabel('X1', fontsize=12)
    ax.set_ylabel('X2', fontsize=12)
    ax.set_title('Decision Boundary', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_label('Predicted Probability', fontsize=10)
    
    plt.tight_layout()
    return fig


def plot_loss_curve(losses: List[float], title: str = "Training Loss") -> plt.Figure:
    """
    Plot loss curve.
    
    Args:
        losses: List of loss values
        title: Plot title
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = range(1, len(losses) + 1)
    ax.plot(epochs, losses, 'b-', linewidth=2, alpha=0.8)
    ax.fill_between(epochs, losses, alpha=0.3)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add current loss value
    if losses:
        ax.text(0.02, 0.98, f'Current Loss: {losses[-1]:.4f}', 
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    return fig


def plot_accuracy_curve(train_accuracies: List[float], test_accuracies: List[float] = None,
                       title: str = "Training Accuracy") -> plt.Figure:
    """
    Plot accuracy curve.
    
    Args:
        train_accuracies: List of training accuracy values
        test_accuracies: List of test accuracy values (optional)
        title: Plot title
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = range(1, len(train_accuracies) + 1)
    ax.plot(epochs, train_accuracies, 'b-', linewidth=2, label='Train', alpha=0.8)
    
    if test_accuracies and len(test_accuracies) > 0:
        ax.plot(epochs, test_accuracies, 'r--', linewidth=2, label='Test', alpha=0.8)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add current accuracy values
    if train_accuracies:
        ax.text(0.02, 0.98, f'Train Acc: {train_accuracies[-1]:.3f}', 
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    if test_accuracies and len(test_accuracies) > 0:
        ax.text(0.02, 0.88, f'Test Acc: {test_accuracies[-1]:.3f}', 
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
    
    plt.tight_layout()
    return fig


def plot_weight_heatmap(weights: np.ndarray, title: str, 
                       xlabel: str = "Input", ylabel: str = "Output") -> plt.Figure:
    """
    Plot weight matrix as heatmap.
    
    Args:
        weights: Weight matrix
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    im = ax.imshow(weights, cmap='RdBu_r', aspect='auto')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Weight Value', fontsize=10)
    
    # Set labels
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add text annotations
    for i in range(weights.shape[0]):
        for j in range(weights.shape[1]):
            text = ax.text(j, i, f'{weights[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=8)
    
    plt.tight_layout()
    return fig


def plot_gradient_norms(gradient_norms: List[Dict[str, float]], 
                       title: str = "Gradient Norms") -> plt.Figure:
    """
    Plot gradient norms over time.
    
    Args:
        gradient_norms: List of gradient norm dictionaries
        title: Plot title
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if not gradient_norms:
        ax.text(0.5, 0.5, 'No gradient data available', 
                ha='center', va='center', transform=ax.transAxes)
        return fig
    
    epochs = range(1, len(gradient_norms) + 1)
    
    # Plot different gradient types
    for key in ['dW1_norm', 'dW2_norm']:
        if key in gradient_norms[0]:
            values = [gn[key] for gn in gradient_norms]
            ax.plot(epochs, values, linewidth=2, label=key.replace('_norm', ''), alpha=0.8)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Gradient Norm', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    return fig


def plot_gradient_field(model, X: np.ndarray, y: np.ndarray,
                       x_range: Tuple[float, float], y_range: Tuple[float, float],
                       n_points: int = 20) -> plt.Figure:
    """
    Plot gradient field visualization.
    
    Args:
        model: MLP model instance
        X: Input data
        y: True labels
        x_range: X coordinate range
        y_range: Y coordinate range
        n_points: Number of points to sample
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Compute gradient field
    x_coords, y_coords, dx, dy = compute_gradient_field(model, X, y, n_points)
    
    # Plot data points
    for class_label in [0, 1]:
        mask = y.flatten() == class_label
        if np.any(mask):
            ax.scatter(X[mask, 0], X[mask, 1], 
                      c=get_color_for_class(class_label), 
                      marker=get_marker_for_class(class_label),
                      s=100, alpha=0.8, edgecolors='black', linewidth=1,
                      label=f'Class {class_label}')
    
    # Plot gradient arrows
    for i in range(len(x_coords)):
        if abs(dx[i]) > 1e-10 or abs(dy[i]) > 1e-10:  # Only plot non-zero gradients
            # Normalize arrow length
            length = np.sqrt(dx[i]**2 + dy[i]**2)
            if length > 0:
                dx_norm = dx[i] / length * 0.1  # Scale for visibility
                dy_norm = dy[i] / length * 0.1
                
                arrow = patches.FancyArrowPatch(
                    (x_coords[i], y_coords[i]),
                    (x_coords[i] + dx_norm, y_coords[i] + dy_norm),
                    arrowstyle='->', mutation_scale=20, color='red', alpha=0.7
                )
                ax.add_patch(arrow)
    
    ax.set_xlabel('X1', fontsize=12)
    ax.set_ylabel('X2', fontsize=12)
    ax.set_title('Gradient Field (∇_x L)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(x_range)
    ax.set_ylim(y_range)
    
    plt.tight_layout()
    return fig


def plot_activation_landscape(model, x_range: Tuple[float, float], 
                             y_range: Tuple[float, float],
                             resolution: int = 50) -> plt.Figure:
    """
    Plot hidden layer activation landscape.
    
    Args:
        model: MLP model instance
        x_range: X coordinate range
        y_range: Y coordinate range
        resolution: Grid resolution
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create activation landscape
    X_grid, Y_grid, activation_grid = create_activation_landscape(
        model, x_range, y_range, resolution
    )
    
    # Plot activation landscape
    contour = ax.contourf(X_grid, Y_grid, activation_grid, levels=50, alpha=0.8, cmap='viridis')
    ax.contour(X_grid, Y_grid, activation_grid, levels=10, colors='black', alpha=0.5, linewidths=0.5)
    
    ax.set_xlabel('X1', fontsize=12)
    ax.set_ylabel('X2', fontsize=12)
    ax.set_title('Hidden Layer Activation Landscape', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_label('Activation Value', fontsize=10)
    
    plt.tight_layout()
    return fig


def plot_parameter_evolution(parameter_history: List[Dict[str, np.ndarray]], 
                           param_name: str) -> plt.Figure:
    """
    Plot parameter evolution over time.
    
    Args:
        parameter_history: List of parameter dictionaries
        param_name: Parameter name to plot
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if not parameter_history or param_name not in parameter_history[0]:
        ax.text(0.5, 0.5, f'No data for {param_name}', 
                ha='center', va='center', transform=ax.transAxes)
        return fig
    
    epochs = range(len(parameter_history))
    
    # Plot parameter norms
    norms = [np.linalg.norm(params[param_name]) for params in parameter_history]
    ax.plot(epochs, norms, 'b-', linewidth=2, alpha=0.8)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel(f'{param_name} Norm', fontsize=12)
    ax.set_title(f'{param_name} Evolution', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_training_summary(losses: List[float], train_accuracies: List[float],
                         test_accuracies: List[float] = None) -> plt.Figure:
    """
    Plot comprehensive training summary.
    
    Args:
        losses: List of loss values
        train_accuracies: List of training accuracy values
        test_accuracies: List of test accuracy values (optional)
        
    Returns:
        Matplotlib figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot loss
    epochs = range(1, len(losses) + 1)
    ax1.plot(epochs, losses, 'b-', linewidth=2, alpha=0.8)
    ax1.fill_between(epochs, losses, alpha=0.3)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.grid(True, alpha=0.3)
    
    # Plot accuracy
    ax2.plot(epochs, train_accuracies, 'b-', linewidth=2, label='Train', alpha=0.8)
    if test_accuracies and len(test_accuracies) > 0:
        ax2.plot(epochs, test_accuracies, 'r--', linewidth=2, label='Test', alpha=0.8)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training Accuracy')
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig
