"""
Activation functions implementation using only NumPy.
Supports ReLU, tanh, and sigmoid with forward and backward passes.
"""

import numpy as np
from typing import Union


class ActivationFunction:
    """
    Activation function class supporting forward and backward passes.
    """
    
    def __init__(self, activation: str = 'relu'):
        """
        Initialize activation function.
        
        Args:
            activation: Type of activation ('relu', 'leaky_relu', 'tanh', 'sigmoid')
        """
        self.activation = activation.lower()
        
        if self.activation not in ['relu', 'leaky_relu', 'tanh', 'sigmoid']:
            raise ValueError(f"Unsupported activation: {activation}")
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass of activation function.
        
        Args:
            x: Input array
            
        Returns:
            Activated output
        """
        if self.activation == 'relu':
            return self._relu_forward(x)
        elif self.activation == 'leaky_relu':
            return self._leaky_relu_forward(x)
        elif self.activation == 'tanh':
            return self._tanh_forward(x)
        elif self.activation == 'sigmoid':
            return self._sigmoid_forward(x)
        else:
            raise ValueError(f"Unknown activation: {self.activation}")
    
    def backward(self, x: np.ndarray) -> np.ndarray:
        """
        Backward pass (derivative) of activation function.
        
        Args:
            x: Input array (same as forward pass input)
            
        Returns:
            Derivative of activation function
        """
        if self.activation == 'relu':
            return self._relu_backward(x)
        elif self.activation == 'leaky_relu':
            return self._leaky_relu_backward(x)
        elif self.activation == 'tanh':
            return self._tanh_backward(x)
        elif self.activation == 'sigmoid':
            return self._sigmoid_backward(x)
        else:
            raise ValueError(f"Unknown activation: {self.activation}")
    
    def _relu_forward(self, x: np.ndarray) -> np.ndarray:
        """ReLU forward pass: max(0, x)"""
        return np.maximum(0, x)
    
    def _relu_backward(self, x: np.ndarray) -> np.ndarray:
        """ReLU backward pass: 1 if x > 0, else 0"""
        return (x > 0).astype(float)
    
    def _leaky_relu_forward(self, x: np.ndarray) -> np.ndarray:
        """Leaky ReLU forward pass: max(0.01x, x)"""
        return np.maximum(0.01 * x, x)
    
    def _leaky_relu_backward(self, x: np.ndarray) -> np.ndarray:
        """Leaky ReLU backward pass: 1 if x > 0, else 0.01"""
        return np.where(x > 0, 1.0, 0.01)
    
    def _tanh_forward(self, x: np.ndarray) -> np.ndarray:
        """Tanh forward pass"""
        return np.tanh(x)
    
    def _tanh_backward(self, x: np.ndarray) -> np.ndarray:
        """Tanh backward pass: 1 - tanh²(x)"""
        tanh_x = np.tanh(x)
        return 1 - tanh_x ** 2
    
    def _sigmoid_forward(self, x: np.ndarray) -> np.ndarray:
        """Sigmoid forward pass: 1 / (1 + exp(-x))"""
        # Clip x to prevent overflow
        x_clipped = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x_clipped))
    
    def _sigmoid_backward(self, x: np.ndarray) -> np.ndarray:
        """Sigmoid backward pass: sigmoid(x) * (1 - sigmoid(x))"""
        sigmoid_x = self._sigmoid_forward(x)
        return sigmoid_x * (1 - sigmoid_x)
    
    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        """
        Static sigmoid function for output layer.
        
        Args:
            x: Input array
            
        Returns:
            Sigmoid output
        """
        # Clip x to prevent overflow
        x_clipped = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x_clipped))
    
    @staticmethod
    def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
        """
        Static sigmoid derivative for output layer.
        
        Args:
            x: Input array
            
        Returns:
            Sigmoid derivative
        """
        sigmoid_x = ActivationFunction.sigmoid(x)
        return sigmoid_x * (1 - sigmoid_x)
    
    def get_name(self) -> str:
        """Get activation function name."""
        return self.activation
    
    def get_equation(self) -> str:
        """Get LaTeX equation for the activation function."""
        if self.activation == 'relu':
            return r"f(x) = \max(0, x)"
        elif self.activation == 'leaky_relu':
            return r"f(x) = \max(0.01x, x)"
        elif self.activation == 'tanh':
            return r"f(x) = \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}"
        elif self.activation == 'sigmoid':
            return r"f(x) = \sigma(x) = \frac{1}{1 + e^{-x}}"
        else:
            return "Unknown activation"
    
    def get_derivative_equation(self) -> str:
        """Get LaTeX equation for the derivative."""
        if self.activation == 'relu':
            return r"f'(x) = \begin{cases} 1 & \text{if } x > 0 \\ 0 & \text{if } x \leq 0 \end{cases}"
        elif self.activation == 'leaky_relu':
            return r"f'(x) = \begin{cases} 1 & \text{if } x > 0 \\ 0.01 & \text{if } x \leq 0 \end{cases}"
        elif self.activation == 'tanh':
            return r"f'(x) = 1 - \tanh^2(x) = \text{sech}^2(x)"
        elif self.activation == 'sigmoid':
            return r"f'(x) = \sigma(x)(1 - \sigma(x))"
        else:
            return "Unknown derivative"
