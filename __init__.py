"""
Core MLP implementation modules.
"""

from .model import MLP
from .activations import ActivationFunction
from .losses import BinaryCrossEntropy, L2Regularization, CombinedLoss
from .optim import Optimizer, LearningRateScheduler
from .data import DatasetGenerator, DrawingBuffer, DatasetManager
from .utils import (
    compute_accuracy, compute_gradient_norms, numerical_gradient_check,
    create_meshgrid, compute_decision_boundary, compute_gradient_field,
    create_activation_landscape, compute_learning_curves
)

__all__ = [
    "MLP", "ActivationFunction", "BinaryCrossEntropy", "L2Regularization", "CombinedLoss",
    "Optimizer", "LearningRateScheduler", "DatasetGenerator", "DrawingBuffer", "DatasetManager",
    "compute_accuracy", "compute_gradient_norms", "numerical_gradient_check",
    "create_meshgrid", "compute_decision_boundary", "compute_gradient_field",
    "create_activation_landscape", "compute_learning_curves"
]
