"""
MLP (Multi-Layer Perceptron) implementation from scratch using only NumPy.
Supports binary classification with configurable architecture and training.
"""

import numpy as np
from typing import Tuple, Optional, Dict, Any
from .activations import ActivationFunction
from .losses import BinaryCrossEntropy
from .optim import Optimizer


class MLP:
    """
    Multi-Layer Perceptron for binary classification.
    Architecture: input(2) -> hidden(H) -> output(1)
    """
    
    def __init__(self, 
                 hidden_units: int = 5,
                 activation: str = 'relu',
                 learning_rate: float = 0.01,
                 l2_lambda: float = 0.0,
                 optimizer: str = 'sgd',
                 momentum: float = 0.9,
                 random_seed: Optional[int] = None):
        """
        Initialize MLP with given parameters.
        
        Args:
            hidden_units: Number of hidden units
            activation: Activation function ('relu', 'tanh', 'sigmoid')
            learning_rate: Learning rate for optimization
            l2_lambda: L2 regularization strength
            optimizer: Optimizer type ('sgd', 'momentum')
            momentum: Momentum coefficient for SGD+Momentum
            random_seed: Random seed for reproducibility
        """
        self.hidden_units = hidden_units
        self.activation_name = activation
        self.learning_rate = learning_rate
        self.l2_lambda = l2_lambda
        self.optimizer_name = optimizer
        self.momentum = momentum
        self.random_seed = random_seed
        
        # Initialize components
        self.activation = ActivationFunction(activation)
        self.loss_fn = BinaryCrossEntropy()
        self.optimizer = Optimizer(optimizer, learning_rate, momentum)
        
        # Model parameters (will be initialized in reset_params)
        self.W1: Optional[np.ndarray] = None  # (2, hidden_units)
        self.b1: Optional[np.ndarray] = None  # (hidden_units,)
        self.W2: Optional[np.ndarray] = None  # (hidden_units, 1)
        self.b2: Optional[np.ndarray] = None  # (1,)
        
        # Cached values for backpropagation
        self._cache: Dict[str, np.ndarray] = {}
        
        # Initialize parameters
        self.reset_params()
    
    def reset_params(self) -> None:
        """Reset model parameters with Xavier initialization."""
        if self.random_seed is not None:
            np.random.seed(self.random_seed)
        
        # Xavier initialization
        self.W1 = np.random.randn(2, self.hidden_units) * np.sqrt(2.0 / (2 + self.hidden_units))
        self.b1 = np.zeros(self.hidden_units)
        self.W2 = np.random.randn(self.hidden_units, 1) * np.sqrt(2.0 / (self.hidden_units + 1))
        self.b2 = np.zeros(1)
        
        # Reset optimizer state
        self.optimizer.reset()
        
        # Clear cache
        self._cache.clear()
    
    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass through the network.
        
        Args:
            X: Input data of shape (N, 2)
            
        Returns:
            Predictions of shape (N, 1)
        """
        # Hidden layer
        z1 = X @ self.W1 + self.b1  # (N, hidden_units)
        a1 = self.activation.forward(z1)  # (N, hidden_units)
        
        # Output layer
        z2 = a1 @ self.W2 + self.b2  # (N, 1)
        y_pred = self.activation.sigmoid(z2)  # (N, 1)
        
        # Cache for backpropagation
        self._cache = {
            'X': X,
            'z1': z1,
            'a1': a1,
            'z2': z2,
            'y_pred': y_pred
        }
        
        return y_pred
    
    def backward(self, y_true: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Backward pass to compute gradients.
        
        Args:
            y_true: True labels of shape (N, 1)
            
        Returns:
            Dictionary containing gradients for all parameters
        """
        if not self._cache:
            raise ValueError("Must call forward() before backward()")
        
        X = self._cache['X']
        z1 = self._cache['z1']
        a1 = self._cache['a1']
        z2 = self._cache['z2']
        y_pred = self._cache['y_pred']
        
        N = X.shape[0]
        
        # Output layer gradients
        dL_dz2 = y_pred - y_true  # (N, 1)
        dL_dW2 = a1.T @ dL_dz2 + self.l2_lambda * self.W2  # (hidden_units, 1)
        dL_db2 = np.sum(dL_dz2, axis=0, keepdims=True)  # (1, 1)
        
        # Hidden layer gradients
        dL_da1 = dL_dz2 @ self.W2.T  # (N, hidden_units)
        dL_dz1 = dL_da1 * self.activation.backward(z1)  # (N, hidden_units)
        dL_dW1 = X.T @ dL_dz1 + self.l2_lambda * self.W1  # (2, hidden_units)
        dL_db1 = np.sum(dL_dz1, axis=0, keepdims=True)  # (1, hidden_units)
        
        return {
            'dW1': dL_dW1,
            'db1': dL_db1,
            'dW2': dL_dW2,
            'db2': dL_db2
        }
    
    def update(self, gradients: Dict[str, np.ndarray]) -> None:
        """
        Update model parameters using the optimizer.
        
        Args:
            gradients: Dictionary containing gradients for all parameters
        """
        # Update parameters
        self.W1, self.b1 = self.optimizer.update(
            self.W1, self.b1, gradients['dW1'], gradients['db1']
        )
        self.W2, self.b2 = self.optimizer.update(
            self.W2, self.b2, gradients['dW2'], gradients['db2']
        )
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make binary predictions.
        
        Args:
            X: Input data of shape (N, 2)
            
        Returns:
            Binary predictions of shape (N, 1)
        """
        y_pred = self.forward(X)
        return (y_pred > 0.5).astype(int)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X: Input data of shape (N, 2)
            
        Returns:
            Prediction probabilities of shape (N, 1)
        """
        return self.forward(X)
    
    def compute_loss(self, X: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute loss for given data.
        
        Args:
            X: Input data of shape (N, 2)
            y_true: True labels of shape (N, 1)
            
        Returns:
            Loss value
        """
        y_pred = self.forward(X)
        loss = self.loss_fn.forward(y_pred, y_true)
        
        # Add L2 regularization
        if self.l2_lambda > 0:
            l2_penalty = self.l2_lambda * (
                np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2)
            )
            loss += l2_penalty
        
        return loss
    
    def get_parameters(self) -> Dict[str, np.ndarray]:
        """Get all model parameters."""
        return {
            'W1': self.W1.copy(),
            'b1': self.b1.copy(),
            'W2': self.W2.copy(),
            'b2': self.b2.copy()
        }
    
    def get_gradient_norms(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
        """
        Compute gradient norms for monitoring.
        
        Args:
            X: Input data of shape (N, 2)
            y_true: True labels of shape (N, 1)
            
        Returns:
            Dictionary containing gradient norms
        """
        gradients = self.backward(y_true)
        return {
            'dW1_norm': np.linalg.norm(gradients['dW1']),
            'dW2_norm': np.linalg.norm(gradients['dW2']),
            'db1_norm': np.linalg.norm(gradients['db1']),
            'db2_norm': np.linalg.norm(gradients['db2'])
        }
    
    def get_parameter_norms(self) -> Dict[str, float]:
        """Get parameter norms for monitoring."""
        return {
            'W1_norm': np.linalg.norm(self.W1),
            'W2_norm': np.linalg.norm(self.W2),
            'b1_norm': np.linalg.norm(self.b1),
            'b2_norm': np.linalg.norm(self.b2)
        }
    
    def get_activation_landscape(self, X: np.ndarray) -> np.ndarray:
        """
        Get hidden layer activations for visualization.
        
        Args:
            X: Input data of shape (N, 2)
            
        Returns:
            Hidden layer activations of shape (N, hidden_units)
        """
        z1 = X @ self.W1 + self.b1
        return self.activation.forward(z1)
