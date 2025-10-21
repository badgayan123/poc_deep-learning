"""
DL Playground - MLP from Scratch
Interactive Streamlit app for teaching Deep Learning fundamentals.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Tuple
import time
import threading
from concurrent.futures import ThreadPoolExecutor

# Import core modules
from dl_core.model import MLP
from dl_core.data import DatasetManager
from dl_core.utils import (
    compute_accuracy, compute_gradient_norms, numerical_gradient_check,
    create_meshgrid, compute_decision_boundary, compute_gradient_field
)

# Import UI modules
from ui.controls import (
    render_dataset_controls, render_model_controls, render_training_controls,
    render_visualization_controls, render_gradient_check_controls,
    render_status_badges, render_dataset_info, render_model_info,
    render_training_info, clear_session_state_flags
)
from ui.plots import (
    plot_decision_boundary, plot_loss_curve, plot_accuracy_curve,
    plot_weight_heatmap, plot_gradient_norms, plot_gradient_field,
    plot_activation_landscape, plot_training_summary
)
from ui.math_explain import (
    render_complete_math_explanation, render_gradient_check_results,
    render_parameter_info, render_training_info as render_math_training_info
)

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
if "training_active" not in st.session_state:
    st.session_state.training_active = False
if "training_thread" not in st.session_state:
    st.session_state.training_thread = None
if "loss_history" not in st.session_state:
    st.session_state.loss_history = []
if "train_acc_history" not in st.session_state:
    st.session_state.train_acc_history = []
if "test_acc_history" not in st.session_state:
    st.session_state.test_acc_history = []
if "gradient_norms_history" not in st.session_state:
    st.session_state.gradient_norms_history = []
if "parameter_history" not in st.session_state:
    st.session_state.parameter_history = []
if "gradient_check_results" not in st.session_state:
    st.session_state.gradient_check_results = {}


def initialize_model(model_config: Dict[str, Any]) -> MLP:
    """Initialize or update the MLP model."""
    return MLP(
        hidden_units=model_config["hidden_units"],
        activation=model_config["activation"],
        learning_rate=model_config["learning_rate"],
        l2_lambda=model_config["l2_lambda"],
        optimizer=model_config["optimizer"],
        momentum=model_config["momentum"],
        random_seed=model_config.get("random_seed", 42)
    )


def generate_dataset(dataset_config: Dict[str, Any]) -> None:
    """Generate dataset based on configuration."""
    dataset_manager = st.session_state.dataset_manager
    
    dataset_manager.generate_dataset(
        dataset_type=dataset_config["dataset_type"],
        n_samples=dataset_config["n_samples"],
        noise=dataset_config["noise"],
        test_size=dataset_config["test_size"]
    )
    
    # Update random seed
    dataset_manager.random_state = dataset_config["random_seed"]


def train_model_one_epoch(model: MLP, X_train: np.ndarray, y_train: np.ndarray,
                         X_test: np.ndarray, y_test: np.ndarray,
                         batch_size: str) -> Dict[str, Any]:
    """Train model for one epoch."""
    # Prepare data
    if batch_size == "full":
        batch_size = len(X_train)
    else:
        batch_size = min(batch_size, len(X_train))
    
    # Shuffle data
    indices = np.random.permutation(len(X_train))
    X_train_shuffled = X_train[indices]
    y_train_shuffled = y_train[indices]
    
    # Train in batches
    total_loss = 0
    n_batches = 0
    
    for i in range(0, len(X_train), batch_size):
        end_idx = min(i + batch_size, len(X_train))
        X_batch = X_train_shuffled[i:end_idx]
        y_batch = y_train_shuffled[i:end_idx]
        
        # Forward pass
        y_pred = model.forward(X_batch)
        
        # Backward pass
        gradients = model.backward(y_batch)
        
        # Update parameters
        model.update(gradients)
        
        # Compute loss
        batch_loss = model.compute_loss(X_batch, y_batch)
        total_loss += batch_loss
        n_batches += 1
    
    # Compute metrics
    avg_loss = total_loss / n_batches
    
    # Predictions for accuracy
    y_train_pred = model.predict(X_train)
    train_accuracy = compute_accuracy(y_train_pred, y_train)
    
    test_accuracy = 0
    if X_test is not None and len(X_test) > 0:
        y_test_pred = model.predict(X_test)
        test_accuracy = compute_accuracy(y_test_pred, y_test)
    
    # Gradient norms
    gradient_norms = model.get_gradient_norms(X_train, y_train)
    
    # Parameter norms
    parameter_norms = model.get_parameter_norms()
    
    return {
        "loss": avg_loss,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "gradient_norms": gradient_norms,
        "parameter_norms": parameter_norms
    }


def run_gradient_check(model: MLP, X: np.ndarray, y: np.ndarray,
                      check_config: Dict[str, Any]) -> Dict[str, Any]:
    """Run gradient checking for model parameters."""
    results = {}
    
    # Get parameters
    params = model.get_parameters()
    
    # Check each parameter
    for param_name in ["W1", "b1", "W2", "b2"]:
        if not check_config.get(f"check_{param_name.lower()}", True):
            continue
        
        param_results = {}
        param = params[param_name]
        
        # Check random elements
        n_elements = min(check_config["n_elements"], param.size)
        flat_indices = np.random.choice(param.size, n_elements, replace=False)
        
        for idx in flat_indices:
            # Convert flat index to multi-dimensional index
            if param.ndim == 1:
                param_idx = (idx,)
            else:
                param_idx = np.unravel_index(idx, param.shape)
            
            # Run gradient check
            relative_error = numerical_gradient_check(
                model, X, y, param_name, param_idx, check_config["epsilon"]
            )
            
            # Get analytical gradient
            gradients = model.backward(y)
            if param_name == "W1":
                analytical = gradients["dW1"][param_idx]
            elif param_name == "b1":
                analytical = gradients["db1"][param_idx]
            elif param_name == "W2":
                analytical = gradients["dW2"][param_idx]
            elif param_name == "b2":
                analytical = gradients["db2"][param_idx]
            
            # Compute numerical gradient
            original_value = param[param_idx]
            param[param_idx] = original_value + check_config["epsilon"]
            model.W1, model.b1, model.W2, model.b2 = params["W1"], params["b1"], params["W2"], params["b2"]
            loss_plus = model.compute_loss(X, y)
            
            param[param_idx] = original_value - check_config["epsilon"]
            model.W1, model.b1, model.W2, model.b2 = params["W1"], params["b1"], params["W2"], params["b2"]
            loss_minus = model.compute_loss(X, y)
            
            numerical = (loss_plus - loss_minus) / (2 * check_config["epsilon"])
            
            # Restore original value
            param[param_idx] = original_value
            model.W1, model.b1, model.W2, model.b2 = params["W1"], params["b1"], params["W2"], params["b2"]
            
            param_results[str(param_idx)] = (analytical, numerical, relative_error)
        
        results[param_name] = param_results
    
    return results


def main():
    """Main application function."""
    # Title and description
    st.title("DL Playground - MLP from Scratch")
    st.markdown("""
    Interactive playground for learning Deep Learning fundamentals with a Multi-Layer Perceptron 
    implemented from scratch using only NumPy. Perfect for understanding the mathematics behind 
    neural networks!
    """)
    
    # Sidebar controls
    with st.sidebar:
        st.header("Controls")
        
        # Dataset controls
        dataset_config = render_dataset_controls()
        
        st.divider()
        
        # Model controls
        model_config = render_model_controls()
        
        st.divider()
        
        # Training controls
        training_controls = render_training_controls()
        
        st.divider()
        
        # Visualization controls
        viz_config = render_visualization_controls()
        
        st.divider()
        
        # Gradient check controls
        gradient_check_config = render_gradient_check_controls()
        
        st.divider()
        
        # Status badges
        render_status_badges()
    
    # Main content area
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Playground", "Training", "Weights & Gradients", 
        "Mathematics", "Exercises"
    ])
    
    with tab1:
        # Playground tab
        st.header("Interactive Playground")
        
        # Generate dataset if needed
        if st.session_state.get("reset_dataset", False):
            generate_dataset(dataset_config)
            st.session_state.reset_dataset = False
            st.rerun()
        
        # Initialize or update model
        if (st.session_state.model is None or 
            st.session_state.get("reset_weights", False) or
            any(st.session_state.model.__dict__[k] != model_config[k] 
                for k in ["hidden_units", "activation", "learning_rate", "l2_lambda", "optimizer", "momentum"])):
            
            st.session_state.model = initialize_model(model_config)
            st.session_state.reset_weights = False
            st.rerun()
        
        # Get dataset
        dataset_manager = st.session_state.dataset_manager
        X_train, y_train, X_test, y_test = dataset_manager.get_combined_data()
        
        if X_train is None or len(X_train) == 0:
            st.warning("Please generate a dataset first!")
            return
        
        # Decision boundary plot
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Create decision boundary plot
            x_range = (X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5)
            y_range = (X_train[:, 1].min() - 0.5, X_train[:, 1].max() + 0.5)
            
            fig = plot_decision_boundary(
                st.session_state.model, X_train, y_train, X_test, y_test,
                x_range, y_range, viz_config["plot_resolution"], viz_config["show_test_data"]
            )
            st.pyplot(fig)
        
        with col2:
            # Dataset info
            render_dataset_info(dataset_manager.get_dataset_info())
            
            # Model info
            model_info = {
                "hidden_units": st.session_state.model.hidden_units,
                "activation": st.session_state.model.activation_name,
                "learning_rate": st.session_state.model.learning_rate,
                "l2_lambda": st.session_state.model.l2_lambda,
                "optimizer": st.session_state.model.optimizer_name,
                "n_parameters": 3 * st.session_state.model.hidden_units + 1
            }
            render_model_info(model_info)
        
        # Training controls
        if training_controls["run_one_epoch"]:
            # Train one epoch
            results = train_model_one_epoch(
                st.session_state.model, X_train, y_train, X_test, y_test,
                model_config["batch_size"]
            )
            
            # Update history
            st.session_state.loss_history.append(results["loss"])
            st.session_state.train_acc_history.append(results["train_accuracy"])
            st.session_state.test_acc_history.append(results["test_accuracy"])
            st.session_state.gradient_norms_history.append(results["gradient_norms"])
            st.session_state.parameter_history.append(st.session_state.model.get_parameters())
            
            # Update session state
            st.session_state.current_epoch = len(st.session_state.loss_history)
            st.session_state.current_loss = results["loss"]
            st.session_state.current_accuracy = results["train_accuracy"]
            
            st.session_state.run_one_epoch = False
            st.rerun()
        
        # Drawing functionality
        if dataset_config["drawing_mode"]:
            st.markdown("**🎨 Click on the plot to add data points!**")
            st.markdown(f"Current class: {dataset_config['current_class']}")
            
            # Handle drawing events (simplified - in real implementation, you'd use plotly or similar)
            if st.button("Add Random Point"):
                x = np.random.uniform(x_range[0], x_range[1])
                y = np.random.uniform(y_range[0], y_range[1])
                dataset_manager.add_drawn_point(x, y)
                st.rerun()
    
    with tab2:
        # Training tab
        st.header("Training Progress")
        
        if not st.session_state.loss_history:
            st.info("No training data available. Run some epochs first!")
            return
        
        # Loss and accuracy curves
        col1, col2 = st.columns(2)
        
        with col1:
            fig_loss = plot_loss_curve(st.session_state.loss_history)
            st.pyplot(fig_loss)
        
        with col2:
            fig_acc = plot_accuracy_curve(
                st.session_state.train_acc_history,
                st.session_state.test_acc_history if viz_config["show_test_accuracy"] else None
            )
            st.pyplot(fig_acc)
        
        # Training summary
        if len(st.session_state.loss_history) > 1:
            fig_summary = plot_training_summary(
                st.session_state.loss_history,
                st.session_state.train_acc_history,
                st.session_state.test_acc_history if viz_config["show_test_accuracy"] else None
            )
            st.pyplot(fig_summary)
        
        # Training info
        if st.session_state.loss_history:
            training_info = {
                "epoch": len(st.session_state.loss_history),
                "loss": st.session_state.loss_history[-1],
                "train_accuracy": st.session_state.train_acc_history[-1],
                "test_accuracy": st.session_state.test_acc_history[-1] if st.session_state.test_acc_history else 0,
                "gradient_norm": sum(st.session_state.gradient_norms_history[-1].values()) if st.session_state.gradient_norms_history else 0,
                "parameter_norm": sum(st.session_state.model.get_parameter_norms().values()) if st.session_state.model else 0
            }
            render_training_info(training_info)
    
    with tab3:
        # Weights & Gradients tab
        st.header("Weights & Gradients")
        
        if st.session_state.model is None:
            st.warning("No model available. Please initialize a model first!")
            return
        
        # Weight heatmaps
        col1, col2 = st.columns(2)
        
        with col1:
            params = st.session_state.model.get_parameters()
            fig_W1 = plot_weight_heatmap(params["W1"], "W1 (Input → Hidden)", "Input", "Hidden")
            st.pyplot(fig_W1)
        
        with col2:
            fig_W2 = plot_weight_heatmap(params["W2"], "W2 (Hidden → Output)", "Hidden", "Output")
            st.pyplot(fig_W2)
        
        # Gradient norms
        if st.session_state.gradient_norms_history:
            fig_grad = plot_gradient_norms(st.session_state.gradient_norms_history)
            st.pyplot(fig_grad)
        
        # Gradient field
        if viz_config["show_gradient_field"] and X_train is not None:
            fig_field = plot_gradient_field(
                st.session_state.model, X_train, y_train,
                x_range, y_range, viz_config["n_gradient_points"]
            )
            st.pyplot(fig_field)
        
        # Activation landscape
        if viz_config["show_activation_landscape"]:
            fig_landscape = plot_activation_landscape(
                st.session_state.model, x_range, y_range
            )
            st.pyplot(fig_landscape)
    
    with tab4:
        # Mathematics tab
        st.header("Mathematical Foundations")
        
        # Complete math explanation
        render_complete_math_explanation()
        
        # Gradient check results
        if st.session_state.gradient_check_results:
            render_gradient_check_results(st.session_state.gradient_check_results)
        
        # Parameter info
        if st.session_state.model:
            render_parameter_info(st.session_state.model.get_parameters())
    
    with tab5:
        # Exercises tab
        st.header("Guided Exercises")
        
        st.markdown("""
        ### 🎯 Learning Objectives
        
        Try these exercises to deepen your understanding:
        
        **1. Architecture Exploration**
        - Start with 1 hidden unit and observe the decision boundary
        - Gradually increase hidden units and see how complexity changes
        - Compare different activation functions (ReLU vs tanh vs sigmoid)
        
        **2. Learning Rate Sensitivity**
        - Try very small learning rates (0.001) and very large ones (0.5)
        - Observe how learning rate affects convergence speed
        - Find the optimal learning rate for each dataset
        
        **3. Regularization Effects**
        - Add L2 regularization and see how it affects overfitting
        - Compare decision boundaries with and without regularization
        - Observe how regularization affects weight magnitudes
        
        **4. Optimizer Comparison**
        - Compare SGD vs SGD+Momentum
        - Adjust momentum coefficient and observe effects
        - See how momentum helps with convergence
        
        **5. Dataset Complexity**
        - Start with XOR (simple) and progress to spirals (complex)
        - Add noise and see how it affects learning
        - Try drawing your own data points
        
        **6. Gradient Analysis**
        - Run gradient checks to verify implementation
        - Observe gradient norms during training
        - See how gradients change with different architectures
        
        **7. Mathematical Understanding**
        - Study the forward and backward pass equations
        - Understand how each component contributes to learning
        - Experiment with different loss functions and activations
        """)
        
        st.markdown("""
        ### 🔬 What to Observe
        
        **Decision Boundary:**
        - How does it change with different architectures?
        - What happens with different activation functions?
        - How does regularization affect the boundary?
        
        **Learning Curves:**
        - Loss should generally decrease over time
        - Accuracy should improve and potentially plateau
        - Look for signs of overfitting (train acc >> test acc)
        
        **Weight Matrices:**
        - Observe weight magnitudes and patterns
        - See how regularization affects weight values
        - Notice how weights change during training
        
        **Gradient Flow:**
        - Gradient norms should generally decrease over time
        - Very large or very small gradients indicate problems
        - Gradient field shows the direction of steepest descent
        """)
    
    # Clear session state flags
    clear_session_state_flags()


if __name__ == "__main__":
    main()
