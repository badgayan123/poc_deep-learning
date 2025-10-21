"""
UI controls for the DL Playground.
Provides Streamlit widgets for user interaction.
"""

import streamlit as st
from typing import Dict, Any, Optional, Tuple
import numpy as np


def render_dataset_controls() -> Dict[str, Any]:
    """Render dataset selection and configuration controls."""
    st.subheader("Dataset Configuration")
    
    # Dataset type selection
    dataset_type = st.selectbox(
        "Dataset Type",
        ["xor", "moons", "circles", "gaussians", "spiral"],
        help="Select the type of synthetic dataset to generate"
    )
    
    # Dataset parameters
    col1, col2 = st.columns(2)
    
    with col1:
        n_samples = st.slider(
            "Number of Samples",
            min_value=50,
            max_value=1000,
            value=200,
            step=50,
            help="Total number of data points to generate"
        )
        
        noise = st.slider(
            "Noise Level",
            min_value=0.0,
            max_value=0.5,
            value=0.1,
            step=0.01,
            help="Amount of noise to add to the dataset"
        )
    
    with col2:
        test_size = st.slider(
            "Test Split",
            min_value=0.1,
            max_value=0.5,
            value=0.2,
            step=0.05,
            help="Fraction of data to use for testing"
        )
        
        random_seed = st.number_input(
            "Random Seed",
            min_value=0,
            max_value=10000,
            value=42,
            help="Seed for reproducible results"
        )
    
    # Drawing controls
    st.markdown("**Interactive Drawing**")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        drawing_mode = st.checkbox(
            "Enable Drawing",
            help="Allow clicking on the plot to add data points"
        )
    
    with col2:
        current_class = st.selectbox(
            "Current Class",
            [0, 1],
            help="Class label for new drawn points"
        )
    
    with col3:
        if st.button("Remove Last Point"):
            st.session_state.remove_last_point = True
    
    # Data reset
    if st.button("Reset Dataset", type="secondary"):
        st.session_state.reset_dataset = True
    
    return {
        "dataset_type": dataset_type,
        "n_samples": n_samples,
        "noise": noise,
        "test_size": test_size,
        "random_seed": random_seed,
        "drawing_mode": drawing_mode,
        "current_class": current_class
    }


def render_model_controls() -> Dict[str, Any]:
    """Render model architecture and hyperparameter controls."""
    st.subheader("Model Configuration")
    
    # Architecture
    col1, col2 = st.columns(2)
    
    with col1:
        hidden_units = st.slider(
            "Hidden Units",
            min_value=1,
            max_value=20,
            value=5,
            help="Number of neurons in the hidden layer"
        )
        
        activation = st.selectbox(
            "Activation Function",
            ["relu", "tanh", "sigmoid"],
            help="Activation function for the hidden layer"
        )
    
    with col2:
        learning_rate = st.slider(
            "Learning Rate",
            min_value=0.001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.3f",
            help="Step size for gradient descent"
        )
        
        l2_lambda = st.slider(
            "L2 Regularization",
            min_value=0.0,
            max_value=0.1,
            value=0.0,
            step=0.001,
            format="%.3f",
            help="L2 regularization strength"
        )
    
    # Optimizer
    st.markdown("**Optimizer Settings**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        optimizer = st.selectbox(
            "Optimizer",
            ["sgd", "momentum"],
            help="Optimization algorithm"
        )
    
    with col2:
        momentum = st.slider(
            "Momentum",
            min_value=0.0,
            max_value=0.99,
            value=0.9,
            step=0.01,
            help="Momentum coefficient for SGD+Momentum"
        )
    
    # Training settings
    st.markdown("**Training Settings**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        max_epochs = st.slider(
            "Max Epochs",
            min_value=10,
            max_value=1000,
            value=100,
            step=10,
            help="Maximum number of training epochs"
        )
        
        batch_size = st.selectbox(
            "Batch Size",
            ["full", 16, 32, 64, 128],
            help="Batch size for training (full = batch gradient descent)"
        )
    
    with col2:
        early_stopping = st.checkbox(
            "Early Stopping",
            help="Stop training if validation loss stops improving"
        )
        
        patience = st.slider(
            "Patience",
            min_value=5,
            max_value=50,
            value=10,
            help="Number of epochs to wait before early stopping"
        )
    
    return {
        "hidden_units": hidden_units,
        "activation": activation,
        "learning_rate": learning_rate,
        "l2_lambda": l2_lambda,
        "optimizer": optimizer,
        "momentum": momentum,
        "max_epochs": max_epochs,
        "batch_size": batch_size,
        "early_stopping": early_stopping,
        "patience": patience
    }


def render_training_controls() -> Dict[str, Any]:
    """Render training control buttons and status."""
    st.subheader("🚀 Training Controls")
    
    # Training buttons
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("▶️ Start Training", type="primary"):
            st.session_state.start_training = True
    
    with col2:
        if st.button("⏸️ Pause Training"):
            st.session_state.pause_training = True
    
    with col3:
        if st.button("⏹️ Stop Training"):
            st.session_state.stop_training = True
    
    # Step controls
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("👆 Run One Epoch"):
            st.session_state.run_one_epoch = True
    
    with col2:
        if st.button("🔄 Reset Weights"):
            st.session_state.reset_weights = True
    
    # Training status
    if st.session_state.get("training_active", False):
        st.success("🟢 Training Active")
    else:
        st.info("🔴 Training Paused")
    
    # Current epoch info
    if "current_epoch" in st.session_state:
        st.metric("Current Epoch", st.session_state.current_epoch)
    
    if "current_loss" in st.session_state:
        st.metric("Current Loss", f"{st.session_state.current_loss:.6f}")
    
    if "current_accuracy" in st.session_state:
        st.metric("Current Accuracy", f"{st.session_state.current_accuracy:.3f}")
    
    return {
        "start_training": st.session_state.get("start_training", False),
        "pause_training": st.session_state.get("pause_training", False),
        "stop_training": st.session_state.get("stop_training", False),
        "run_one_epoch": st.session_state.get("run_one_epoch", False),
        "reset_weights": st.session_state.get("reset_weights", False)
    }


def render_visualization_controls() -> Dict[str, Any]:
    """Render visualization and display controls."""
    st.subheader("📈 Visualization Settings")
    
    # Plot controls
    col1, col2 = st.columns(2)
    
    with col1:
        show_test_data = st.checkbox(
            "Show Test Data",
            value=True,
            help="Display test data points on decision boundary plot"
        )
        
        show_gradient_field = st.checkbox(
            "Show Gradient Field",
            value=False,
            help="Display gradient field arrows"
        )
    
    with col2:
        show_activation_landscape = st.checkbox(
            "Show Activation Landscape",
            value=False,
            help="Display hidden layer activation landscape"
        )
        
        plot_resolution = st.slider(
            "Plot Resolution",
            min_value=50,
            max_value=200,
            value=100,
            help="Resolution for decision boundary plots"
        )
    
    # Gradient field settings
    if show_gradient_field:
        st.markdown("**Gradient Field Settings**")
        
        n_gradient_points = st.slider(
            "Gradient Points",
            min_value=5,
            max_value=50,
            value=20,
            help="Number of points to show gradient arrows for"
        )
    
    # Learning curves
    st.markdown("**Learning Curves**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        smooth_curves = st.checkbox(
            "Smooth Curves",
            value=True,
            help="Apply smoothing to learning curves"
        )
    
    with col2:
        show_test_accuracy = st.checkbox(
            "Show Test Accuracy",
            value=True,
            help="Display test accuracy on learning curves"
        )
    
    return {
        "show_test_data": show_test_data,
        "show_gradient_field": show_gradient_field,
        "show_activation_landscape": show_activation_landscape,
        "plot_resolution": plot_resolution,
        "n_gradient_points": n_gradient_points if show_gradient_field else 20,
        "smooth_curves": smooth_curves,
        "show_test_accuracy": show_test_accuracy
    }


def render_gradient_check_controls() -> Dict[str, Any]:
    """Render gradient checking controls."""
    st.subheader("🔍 Gradient Checking")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Run Gradient Check", type="secondary"):
            st.session_state.run_gradient_check = True
    
    with col2:
        epsilon = st.number_input(
            "Epsilon",
            min_value=1e-8,
            max_value=1e-5,
            value=1e-7,
            step=1e-8,
            format="%.2e",
            help="Step size for finite difference approximation"
        )
    
    # Gradient check parameters
    st.markdown("**Parameters to Check**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        check_W1 = st.checkbox("Check W1", value=True)
        check_b1 = st.checkbox("Check b1", value=True)
    
    with col2:
        check_W2 = st.checkbox("Check W2", value=True)
        check_b2 = st.checkbox("Check b2", value=True)
    
    # Number of elements to check
    n_elements = st.slider(
        "Elements to Check",
        min_value=1,
        max_value=10,
        value=3,
        help="Number of random elements to check per parameter"
    )
    
    return {
        "run_gradient_check": st.session_state.get("run_gradient_check", False),
        "epsilon": epsilon,
        "check_W1": check_W1,
        "check_b1": check_b1,
        "check_W2": check_W2,
        "check_b2": check_b2,
        "n_elements": n_elements
    }


def render_status_badges() -> None:
    """Render status badges for current state."""
    st.subheader("📊 Status")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.session_state.get("training_active", False):
            st.success("🟢 Training Running")
        else:
            st.info("🔴 Training Paused")
    
    with col2:
        if st.session_state.get("batch_size", "full") != "full":
            st.info("📦 Mini-batch Active")
        else:
            st.info("📦 Full Batch")
    
    with col3:
        if st.session_state.get("optimizer", "sgd") == "momentum":
            st.info("⚡ Momentum Active")
        else:
            st.info("⚡ SGD Only")


def render_dataset_info(dataset_info: Dict[str, Any]) -> None:
    """Render dataset information."""
    if not dataset_info:
        return
    
    st.subheader("📊 Dataset Info")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Dataset Type", dataset_info.get("dataset_type", "N/A"))
        st.metric("Train Samples", dataset_info.get("n_train", 0))
        st.metric("Test Samples", dataset_info.get("n_test", 0))
    
    with col2:
        st.metric("Drawn Points", dataset_info.get("n_drawn", 0))
        st.metric("Train Balance", f"{dataset_info.get('train_balance', 0):.3f}")
        st.metric("Test Balance", f"{dataset_info.get('test_balance', 0):.3f}")


def render_model_info(model_info: Dict[str, Any]) -> None:
    """Render model information."""
    if not model_info:
        return
    
    st.subheader("🧠 Model Info")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Hidden Units", model_info.get("hidden_units", "N/A"))
        st.metric("Activation", model_info.get("activation", "N/A"))
        st.metric("Learning Rate", f"{model_info.get('learning_rate', 0):.3f}")
    
    with col2:
        st.metric("Optimizer", model_info.get("optimizer", "N/A"))
        st.metric("L2 Lambda", f"{model_info.get('l2_lambda', 0):.3f}")
        st.metric("Parameters", model_info.get("n_parameters", "N/A"))


def render_training_info(training_info: Dict[str, Any]) -> None:
    """Render training information."""
    if not training_info:
        return
    
    st.subheader("🚀 Training Info")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Epoch", training_info.get("epoch", 0))
        st.metric("Loss", f"{training_info.get('loss', 0):.6f}")
    
    with col2:
        st.metric("Train Acc", f"{training_info.get('train_accuracy', 0):.3f}")
        st.metric("Test Acc", f"{training_info.get('test_accuracy', 0):.3f}")
    
    with col3:
        st.metric("Grad Norm", f"{training_info.get('gradient_norm', 0):.3f}")
        st.metric("Param Norm", f"{training_info.get('parameter_norm', 0):.3f}")


def clear_session_state_flags() -> None:
    """Clear temporary session state flags."""
    flags_to_clear = [
        "start_training", "pause_training", "stop_training",
        "run_one_epoch", "reset_weights", "reset_dataset",
        "remove_last_point", "run_gradient_check"
    ]
    
    for flag in flags_to_clear:
        if flag in st.session_state:
            del st.session_state[flag]
