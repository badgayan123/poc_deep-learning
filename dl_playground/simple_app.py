"""
Simple DL Playground - MLP from Scratch
A simplified version that works without Unicode issues.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Tuple
import time

# Import core modules
from dl_core.model import MLP
from dl_core.data import DatasetManager
from dl_core.utils import compute_accuracy

# Page configuration
st.set_page_config(
    page_title="DL Playground - MLP from Scratch",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "model" not in st.session_state:
    st.session_state.model = None
if "dataset_manager" not in st.session_state:
    st.session_state.dataset_manager = DatasetManager()
if "loss_history" not in st.session_state:
    st.session_state.loss_history = []
if "train_acc_history" not in st.session_state:
    st.session_state.train_acc_history = []

def main():
    """Main application function."""
    # Title and description
    st.title("🧠 DL Playground - MLP from Scratch")
    st.markdown("""
    Interactive playground for learning Deep Learning fundamentals with a Multi-Layer Perceptron 
    implemented from scratch using only NumPy. Perfect for understanding the mathematics behind 
    neural networks!
    """)
    
    # Sidebar controls
    with st.sidebar:
        st.header("Controls")
        
        # Dataset selection
        dataset_type = st.selectbox(
            "Dataset Type",
            ["xor", "moons", "circles", "gaussians", "spiral"],
            help="Select the type of synthetic dataset to generate"
        )
        
        # Model parameters
        hidden_units = st.slider("Hidden Units", 1, 20, 5)
        activation = st.selectbox("Activation", ["relu", "tanh", "sigmoid"])
        learning_rate = st.slider("Learning Rate", 0.001, 1.0, 0.01, 0.001)
        
        # Training controls
        if st.button("Generate Dataset"):
            st.session_state.dataset_manager.generate_dataset(
                dataset_type=dataset_type,
                n_samples=200,
                noise=0.1,
                test_size=0.2
            )
            st.session_state.model = MLP(
                hidden_units=hidden_units,
                activation=activation,
                learning_rate=learning_rate
            )
            st.session_state.loss_history = []
            st.session_state.train_acc_history = []
            st.rerun()
        
        if st.button("Train One Epoch"):
            if st.session_state.model is not None:
                X_train, y_train, X_test, y_test = st.session_state.dataset_manager.get_combined_data()
                
                # Train one epoch
                y_pred = st.session_state.model.forward(X_train)
                gradients = st.session_state.model.backward(y_train)
                st.session_state.model.update(gradients)
                
                # Compute metrics
                loss = st.session_state.model.compute_loss(X_train, y_train)
                accuracy = compute_accuracy(y_pred, y_train)
                
                # Update history
                st.session_state.loss_history.append(loss)
                st.session_state.train_acc_history.append(accuracy)
                
                st.rerun()
    
    # Main content
    if st.session_state.model is not None:
        X_train, y_train, X_test, y_test = st.session_state.dataset_manager.get_combined_data()
        
        # Create decision boundary plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Generate meshgrid for decision boundary
        x_min, x_max = X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5
        y_min, y_max = X_train[:, 1].min() - 0.5, X_train[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                            np.linspace(y_min, y_max, 100))
        
        # Get predictions for meshgrid
        grid_points = np.column_stack([xx.ravel(), yy.ravel()])
        Z = st.session_state.model.predict_proba(grid_points)
        Z = Z.reshape(xx.shape)
        
        # Plot decision boundary
        ax.contourf(xx, yy, Z, levels=50, alpha=0.8, cmap='RdYlBu')
        ax.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2)
        
        # Plot training data
        for class_label in [0, 1]:
            mask = y_train.flatten() == class_label
            if np.any(mask):
                color = 'red' if class_label == 1 else 'blue'
                marker = 'o' if class_label == 1 else 's'
                ax.scatter(X_train[mask, 0], X_train[mask, 1], 
                          c=color, marker=marker, s=100, alpha=0.8, 
                          edgecolors='black', linewidth=1,
                          label=f'Class {class_label}')
        
        ax.set_xlabel('X1')
        ax.set_ylabel('X2')
        ax.set_title('Decision Boundary')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)
        
        # Show training progress
        if st.session_state.loss_history:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Loss Curve")
                fig_loss, ax_loss = plt.subplots(figsize=(8, 4))
                ax_loss.plot(st.session_state.loss_history, 'b-', linewidth=2)
                ax_loss.set_xlabel('Epoch')
                ax_loss.set_ylabel('Loss')
                ax_loss.set_title('Training Loss')
                ax_loss.grid(True, alpha=0.3)
                st.pyplot(fig_loss)
            
            with col2:
                st.subheader("Accuracy Curve")
                fig_acc, ax_acc = plt.subplots(figsize=(8, 4))
                ax_acc.plot(st.session_state.train_acc_history, 'g-', linewidth=2)
                ax_acc.set_xlabel('Epoch')
                ax_acc.set_ylabel('Accuracy')
                ax_acc.set_title('Training Accuracy')
                ax_acc.set_ylim(0, 1)
                ax_acc.grid(True, alpha=0.3)
                st.pyplot(fig_acc)
        
        # Show current metrics
        if st.session_state.loss_history:
            st.metric("Current Loss", f"{st.session_state.loss_history[-1]:.4f}")
            st.metric("Current Accuracy", f"{st.session_state.train_acc_history[-1]:.3f}")
    
    else:
        st.info("Please generate a dataset to get started!")

if __name__ == "__main__":
    main()
