"""
Loss functions implementation using only NumPy.
Supports binary cross-entropy loss with numerical stability.
"""

import numpy as np
from typing import Union


class BinaryCrossEntropy:
    """
    Binary Cross-Entropy loss function with numerical stability.
    """
    
    def __init__(self, epsilon: float = 1e-15):
        """
        Initialize binary cross-entropy loss.
        
        Args:
            epsilon: Small value to prevent log(0)
        """
        self.epsilon = epsilon
    
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute binary cross-entropy loss.
        
        Args:
            y_pred: Predicted probabilities of shape (N, 1)
            y_true: True binary labels of shape (N, 1)
            
        Returns:
            Average loss value
        """
        # Clip predictions to prevent log(0)
        y_pred_clipped = np.clip(y_pred, self.epsilon, 1 - self.epsilon)
        
        # Compute loss: -1/N * sum(y * log(y_pred) + (1-y) * log(1-y_pred))
        loss = -np.mean(
            y_true * np.log(y_pred_clipped) + 
            (1 - y_true) * np.log(1 - y_pred_clipped)
        )
        
        return float(loss)
    
    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """
        Compute gradient of binary cross-entropy loss.
        
        Args:
            y_pred: Predicted probabilities of shape (N, 1)
            y_true: True binary labels of shape (N, 1)
            
        Returns:
            Gradient of shape (N, 1)
        """
        # Clip predictions to prevent division by zero
        y_pred_clipped = np.clip(y_pred, self.epsilon, 1 - self.epsilon)
        
        # Gradient: (y_pred - y_true) / (y_pred * (1 - y_pred))
        # Simplified to: y_pred - y_true for sigmoid output
        gradient = y_pred_clipped - y_true
        
        return gradient
    
    def get_equation(self) -> str:
        """Get LaTeX equation for binary cross-entropy loss."""
        return r"L = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1-y_i) \log(1-\hat{y}_i) \right]"
    
    def get_derivative_equation(self) -> str:
        """Get LaTeX equation for the derivative."""
        return r"\frac{\partial L}{\partial \hat{y}} = \frac{\hat{y} - y}{\hat{y}(1-\hat{y})}"


class L2Regularization:
    """
    L2 regularization (weight decay) implementation.
    """
    
    def __init__(self, lambda_reg: float = 0.01):
        """
        Initialize L2 regularization.
        
        Args:
            lambda_reg: Regularization strength
        """
        self.lambda_reg = lambda_reg
    
    def forward(self, weights: list) -> float:
        """
        Compute L2 regularization penalty.
        
        Args:
            weights: List of weight matrices
            
        Returns:
            L2 penalty value
        """
        penalty = 0.0
        for W in weights:
            penalty += np.sum(W ** 2)
        
        return self.lambda_reg * penalty
    
    def backward(self, weights: list) -> list:
        """
        Compute L2 regularization gradients.
        
        Args:
            weights: List of weight matrices
            
        Returns:
            List of gradient matrices
        """
        gradients = []
        for W in weights:
            gradients.append(2 * self.lambda_reg * W)
        
        return gradients
    
    def get_equation(self) -> str:
        """Get LaTeX equation for L2 regularization."""
        return r"R(W) = \lambda \sum_{i,j} W_{i,j}^2"
    
    def get_derivative_equation(self) -> str:
        """Get LaTeX equation for L2 regularization derivative."""
        return r"\frac{\partial R}{\partial W} = 2\lambda W"


class CombinedLoss:
    """
    Combined loss function with cross-entropy and L2 regularization.
    """
    
    def __init__(self, lambda_reg: float = 0.01, epsilon: float = 1e-15):
        """
        Initialize combined loss.
        
        Args:
            lambda_reg: L2 regularization strength
            epsilon: Small value for numerical stability
        """
        self.ce_loss = BinaryCrossEntropy(epsilon)
        self.l2_reg = L2Regularization(lambda_reg)
    
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray, weights: list) -> float:
        """
        Compute combined loss.
        
        Args:
            y_pred: Predicted probabilities
            y_true: True labels
            weights: List of weight matrices
            
        Returns:
            Combined loss value
        """
        ce_loss = self.ce_loss.forward(y_pred, y_true)
        l2_penalty = self.l2_reg.forward(weights)
        
        return ce_loss + l2_penalty
    
    def get_equation(self) -> str:
        """Get LaTeX equation for combined loss."""
        return r"L_{total} = L_{CE} + \lambda \sum_{i,j} W_{i,j}^2"
