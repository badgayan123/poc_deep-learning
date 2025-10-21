"""
Dataset generation and management using scikit-learn and NumPy.
Supports synthetic datasets and interactive drawing functionality.
"""

import numpy as np
from sklearn.datasets import make_moons, make_circles, make_classification
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Optional, Dict, Any
import random


class DatasetGenerator:
    """
    Generate synthetic datasets for binary classification.
    """
    
    @staticmethod
    def generate_xor(n_samples: int = 200, noise: float = 0.0, random_state: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate XOR dataset.
        
        Args:
            n_samples: Number of samples
            noise: Noise level (0-1)
            random_state: Random seed
            
        Returns:
            X, y arrays
        """
        if random_state is not None:
            np.random.seed(random_state)
        
        # Generate XOR pattern
        X = np.random.uniform(-1, 1, (n_samples, 2))
        y = ((X[:, 0] > 0) != (X[:, 1] > 0)).astype(int)
        
        # Add noise
        if noise > 0:
            noise_mask = np.random.random(n_samples) < noise
            y[noise_mask] = 1 - y[noise_mask]
        
        return X, y.reshape(-1, 1)
    
    @staticmethod
    def generate_moons(n_samples: int = 200, noise: float = 0.1, random_state: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate two moons dataset.
        
        Args:
            n_samples: Number of samples
            noise: Noise level (0-1)
            random_state: Random seed
            
        Returns:
            X, y arrays
        """
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
        return X, y.reshape(-1, 1)
    
    @staticmethod
    def generate_circles(n_samples: int = 200, noise: float = 0.1, random_state: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate two circles dataset.
        
        Args:
            n_samples: Number of samples
            noise: Noise level (0-1)
            random_state: Random seed
            
        Returns:
            X, y arrays
        """
        X, y = make_circles(n_samples=n_samples, noise=noise, random_state=random_state)
        return X, y.reshape(-1, 1)
    
    @staticmethod
    def generate_gaussians(n_samples: int = 200, noise: float = 0.1, random_state: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate linearly separable Gaussian dataset.
        
        Args:
            n_samples: Number of samples
            noise: Noise level (0-1)
            random_state: Random seed
            
        Returns:
            X, y arrays
        """
        if random_state is not None:
            np.random.seed(random_state)
        
        # Generate two Gaussian clusters
        n_samples_per_class = n_samples // 2
        
        # Class 0: centered at (-1, -1)
        X0 = np.random.multivariate_normal([-1, -1], [[0.5, 0], [0, 0.5]], n_samples_per_class)
        y0 = np.zeros(n_samples_per_class)
        
        # Class 1: centered at (1, 1)
        X1 = np.random.multivariate_normal([1, 1], [[0.5, 0], [0, 0.5]], n_samples_per_class)
        y1 = np.ones(n_samples_per_class)
        
        # Combine
        X = np.vstack([X0, X1])
        y = np.hstack([y0, y1])
        
        # Add noise
        if noise > 0:
            noise_mask = np.random.random(n_samples) < noise
            y[noise_mask] = 1 - y[noise_mask]
        
        return X, y.reshape(-1, 1)
    
    @staticmethod
    def generate_spiral(n_samples: int = 200, noise: float = 0.1, random_state: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate spiral dataset.
        
        Args:
            n_samples: Number of samples
            noise: Noise level (0-1)
            random_state: Random seed
            
        Returns:
            X, y arrays
        """
        if random_state is not None:
            np.random.seed(random_state)
        
        n_samples_per_class = n_samples // 2
        
        # Generate spiral data
        t = np.linspace(0, 4 * np.pi, n_samples_per_class)
        
        # Class 0: outer spiral
        r0 = t + 0.5
        X0 = np.column_stack([r0 * np.cos(t), r0 * np.sin(t)])
        y0 = np.zeros(n_samples_per_class)
        
        # Class 1: inner spiral
        r1 = t + 0.5
        X1 = np.column_stack([r1 * np.cos(t + np.pi), r1 * np.sin(t + np.pi)])
        y1 = np.ones(n_samples_per_class)
        
        # Combine
        X = np.vstack([X0, X1])
        y = np.hstack([y0, y1])
        
        # Add noise
        if noise > 0:
            noise_scale = noise * 0.5
            X += np.random.normal(0, noise_scale, X.shape)
        
        return X, y.reshape(-1, 1)


class DrawingBuffer:
    """
    Handle interactive drawing of data points.
    """
    
    def __init__(self):
        """Initialize drawing buffer."""
        self.points: List[np.ndarray] = []
        self.labels: List[int] = []
        self.current_class: int = 0
    
    def add_point(self, x: float, y: float) -> None:
        """
        Add a point to the drawing buffer.
        
        Args:
            x: X coordinate
            y: Y coordinate
        """
        self.points.append(np.array([x, y]))
        self.labels.append(self.current_class)
    
    def remove_last_point(self) -> None:
        """Remove the last added point."""
        if self.points:
            self.points.pop()
            self.labels.pop()
    
    def clear(self) -> None:
        """Clear all points."""
        self.points.clear()
        self.labels.clear()
    
    def toggle_class(self) -> None:
        """Toggle current class label."""
        self.current_class = 1 - self.current_class
    
    def get_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get current drawn data.
        
        Returns:
            X, y arrays
        """
        if not self.points:
            return np.array([]).reshape(0, 2), np.array([]).reshape(0, 1)
        
        X = np.array(self.points)
        y = np.array(self.labels).reshape(-1, 1)
        
        return X, y
    
    def get_current_class(self) -> int:
        """Get current class label."""
        return self.current_class
    
    def get_n_points(self) -> int:
        """Get number of points."""
        return len(self.points)


class DatasetManager:
    """
    Manage datasets and train/test splits.
    """
    
    def __init__(self, random_state: Optional[int] = None):
        """
        Initialize dataset manager.
        
        Args:
            random_state: Random seed
        """
        self.random_state = random_state
        self.drawing_buffer = DrawingBuffer()
        self.current_dataset: Optional[str] = None
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.X_test: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None
        self.X_drawn: Optional[np.ndarray] = None
        self.y_drawn: Optional[np.ndarray] = None
    
    def generate_dataset(self, 
                        dataset_type: str, 
                        n_samples: int = 200, 
                        noise: float = 0.1,
                        test_size: float = 0.2) -> None:
        """
        Generate a synthetic dataset.
        
        Args:
            dataset_type: Type of dataset ('xor', 'moons', 'circles', 'gaussians', 'spiral')
            n_samples: Number of samples
            noise: Noise level
            test_size: Test set size
        """
        self.current_dataset = dataset_type
        
        # Generate dataset
        if dataset_type == 'xor':
            X, y = DatasetGenerator.generate_xor(n_samples, noise, self.random_state)
        elif dataset_type == 'moons':
            X, y = DatasetGenerator.generate_moons(n_samples, noise, self.random_state)
        elif dataset_type == 'circles':
            X, y = DatasetGenerator.generate_circles(n_samples, noise, self.random_state)
        elif dataset_type == 'gaussians':
            X, y = DatasetGenerator.generate_gaussians(n_samples, noise, self.random_state)
        elif dataset_type == 'spiral':
            X, y = DatasetGenerator.generate_spiral(n_samples, noise, self.random_state)
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")
        
        # Split into train/test
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # Clear drawn data
        self.X_drawn = None
        self.y_drawn = None
    
    def add_drawn_point(self, x: float, y: float) -> None:
        """Add a drawn point to the dataset."""
        self.drawing_buffer.add_point(x, y)
        self.X_drawn, self.y_drawn = self.drawing_buffer.get_data()
    
    def remove_last_drawn_point(self) -> None:
        """Remove the last drawn point."""
        self.drawing_buffer.remove_last_point()
        self.X_drawn, self.y_drawn = self.drawing_buffer.get_data()
    
    def toggle_drawing_class(self) -> None:
        """Toggle drawing class label."""
        self.drawing_buffer.toggle_class()
    
    def clear_drawn_data(self) -> None:
        """Clear all drawn data."""
        self.drawing_buffer.clear()
        self.X_drawn = None
        self.y_drawn = None
    
    def get_combined_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Get combined synthetic and drawn data.
        
        Returns:
            X_train, y_train, X_test, y_test
        """
        if self.X_drawn is not None and len(self.X_drawn) > 0:
            # Combine synthetic and drawn data
            X_train_combined = np.vstack([self.X_train, self.X_drawn])
            y_train_combined = np.vstack([self.y_train, self.y_drawn])
            
            return X_train_combined, y_train_combined, self.X_test, self.y_test
        else:
            return self.X_train, self.y_train, self.X_test, self.y_test
    
    def get_dataset_info(self) -> Dict[str, Any]:
        """Get information about current dataset."""
        if self.X_train is None:
            return {}
        
        X_train, y_train, X_test, y_test = self.get_combined_data()
        
        return {
            'dataset_type': self.current_dataset,
            'n_train': len(X_train),
            'n_test': len(X_test),
            'n_drawn': len(self.X_drawn) if self.X_drawn is not None else 0,
            'train_balance': np.mean(y_train),
            'test_balance': np.mean(y_test),
            'x_range': [float(np.min(X_train[:, 0])), float(np.max(X_train[:, 0]))],
            'y_range': [float(np.min(X_train[:, 1])), float(np.max(X_train[:, 1]))]
        }
    
    def reset(self) -> None:
        """Reset dataset manager."""
        self.current_dataset = None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.X_drawn = None
        self.y_drawn = None
        self.drawing_buffer.clear()
