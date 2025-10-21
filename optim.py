"""
Optimization algorithms implementation using only NumPy.
Supports SGD and SGD with Momentum.
"""

import numpy as np
from typing import Tuple, Optional


class Optimizer:
    """
    Optimizer base class supporting SGD and SGD with Momentum.
    """
    
    def __init__(self, optimizer_type: str = 'sgd', learning_rate: float = 0.01, momentum: float = 0.9):
        """
        Initialize optimizer.
        
        Args:
            optimizer_type: Type of optimizer ('sgd', 'momentum')
            learning_rate: Learning rate
            momentum: Momentum coefficient for SGD+Momentum
        """
        self.optimizer_type = optimizer_type.lower()
        self.learning_rate = learning_rate
        self.momentum = momentum
        
        # Momentum state
        self.v_W: Optional[np.ndarray] = None
        self.v_b: Optional[np.ndarray] = None
        
        if self.optimizer_type not in ['sgd', 'momentum']:
            raise ValueError(f"Unsupported optimizer: {optimizer_type}")
    
    def reset(self) -> None:
        """Reset optimizer state."""
        self.v_W = None
        self.v_b = None
    
    def update(self, W: np.ndarray, b: np.ndarray, dW: np.ndarray, db: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Update parameters using the optimizer.
        
        Args:
            W: Weight matrix
            b: Bias vector
            dW: Weight gradients
            db: Bias gradients
            
        Returns:
            Updated weight and bias matrices
        """
        if self.optimizer_type == 'sgd':
            return self._sgd_update(W, b, dW, db)
        elif self.optimizer_type == 'momentum':
            return self._momentum_update(W, b, dW, db)
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer_type}")
    
    def _sgd_update(self, W: np.ndarray, b: np.ndarray, dW: np.ndarray, db: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """SGD update rule."""
        W_new = W - self.learning_rate * dW
        b_new = b - self.learning_rate * db
        
        return W_new, b_new
    
    def _momentum_update(self, W: np.ndarray, b: np.ndarray, dW: np.ndarray, db: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """SGD with Momentum update rule."""
        # Initialize velocity if first update
        if self.v_W is None:
            self.v_W = np.zeros_like(W)
        if self.v_b is None:
            self.v_b = np.zeros_like(b)
        
        # Update velocity
        self.v_W = self.momentum * self.v_W + self.learning_rate * dW
        self.v_b = self.momentum * self.v_b + self.learning_rate * db
        
        # Update parameters
        W_new = W - self.v_W
        b_new = b - self.v_b
        
        return W_new, b_new
    
    def get_name(self) -> str:
        """Get optimizer name."""
        return self.optimizer_type
    
    def get_equation(self) -> str:
        """Get LaTeX equation for the optimizer."""
        if self.optimizer_type == 'sgd':
            return r"W_{t+1} = W_t - \alpha \nabla_W L"
        elif self.optimizer_type == 'momentum':
            return r"v_{t+1} = \beta v_t + \alpha \nabla_W L \\ W_{t+1} = W_t - v_{t+1}"
        else:
            return "Unknown optimizer"
    
    def get_parameters(self) -> dict:
        """Get optimizer parameters."""
        return {
            'learning_rate': self.learning_rate,
            'momentum': self.momentum if self.optimizer_type == 'momentum' else None
        }
    
    def set_learning_rate(self, lr: float) -> None:
        """Update learning rate."""
        self.learning_rate = lr
    
    def set_momentum(self, momentum: float) -> None:
        """Update momentum coefficient."""
        self.momentum = momentum
        if self.optimizer_type == 'sgd':
            self.optimizer_type = 'momentum'


class LearningRateScheduler:
    """
    Learning rate scheduler for adaptive learning rates.
    """
    
    def __init__(self, initial_lr: float = 0.01, decay_type: str = 'none', decay_rate: float = 0.95):
        """
        Initialize learning rate scheduler.
        
        Args:
            initial_lr: Initial learning rate
            decay_type: Type of decay ('none', 'exponential', 'step')
            decay_rate: Decay rate
        """
        self.initial_lr = initial_lr
        self.current_lr = initial_lr
        self.decay_type = decay_type
        self.decay_rate = decay_rate
        self.step_count = 0
    
    def step(self) -> float:
        """
        Update learning rate and return current value.
        
        Returns:
            Current learning rate
        """
        self.step_count += 1
        
        if self.decay_type == 'exponential':
            self.current_lr = self.initial_lr * (self.decay_rate ** self.step_count)
        elif self.decay_type == 'step':
            if self.step_count % 10 == 0:  # Decay every 10 steps
                self.current_lr *= self.decay_rate
        
        return self.current_lr
    
    def reset(self) -> None:
        """Reset scheduler to initial state."""
        self.current_lr = self.initial_lr
        self.step_count = 0
    
    def get_equation(self) -> str:
        """Get LaTeX equation for the scheduler."""
        if self.decay_type == 'exponential':
            return r"\alpha_t = \alpha_0 \cdot \gamma^t"
        elif self.decay_type == 'step':
            return r"\alpha_t = \alpha_0 \cdot \gamma^{\lfloor t/10 \rfloor}"
        else:
            return r"\alpha_t = \alpha_0"
