"""
Beautiful DL Playground - MLP from Scratch
Enhanced UI with better controls and layout.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Tuple
import time

# Import core modules
from dl_core.model import MLP
from dl_core.data import DatasetManager
from dl_core.utils import compute_accuracy, create_meshgrid, compute_decision_boundary

# Page configuration
st.set_page_config(
    page_title="DL Playground - MLP from Scratch",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .control-section {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #667eea;
    }
    
    .status-running {
        background: #d4edda;
        color: #155724;
        padding: 0.5rem;
        border-radius: 5px;
        border: 1px solid #c3e6cb;
    }
    
    .status-paused {
        background: #fff3cd;
        color: #856404;
        padding: 0.5rem;
        border-radius: 5px;
        border: 1px solid #ffeaa7;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-weight: bold;
        transition: all 0.3s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "model" not in st.session_state:
    st.session_state.model = None
if "dataset_manager" not in st.session_state:
    st.session_state.dataset_manager = DatasetManager()
if "loss_history" not in st.session_state:
    st.session_state.loss_history = []
if "train_acc_history" not in st.session_state:
    st.session_state.train_acc_history = []
if "test_acc_history" not in st.session_state:
    st.session_state.test_acc_history = []
if "training_active" not in st.session_state:
    st.session_state.training_active = False

def render_sidebar():
    """Render beautiful sidebar with organized controls."""
    
    # Header
    st.markdown("""
    <div class="main-header">🧠 DL Playground</div>
    <div class="sub-header">MLP from Scratch</div>
    """, unsafe_allow_html=True)
    
    # Status Section
    st.markdown("### 📊 Status")
    if st.session_state.training_active:
        st.markdown('<div class="status-running">🟢 Training Active</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-paused">🔴 Training Paused</div>', unsafe_allow_html=True)
    
    # Dataset Section
    with st.expander("📊 Dataset Configuration", expanded=True):
        dataset_type = st.selectbox(
            "Dataset Type",
            ["xor", "moons", "circles", "gaussians", "spiral"],
            help="Choose the complexity level of your dataset"
        )
        
        col1, col2 = st.columns(2)
        with col1:
            n_samples = st.slider("Samples", 50, 1000, 200, 50)
            noise = st.slider("Noise", 0.0, 0.5, 0.1, 0.01)
        with col2:
            test_size = st.slider("Test Split", 0.1, 0.5, 0.2, 0.05)
            random_seed = st.number_input("Seed", 0, 10000, 42)
        
        if st.button("🎯 Generate Dataset", type="primary"):
            st.session_state.dataset_manager.random_seed = random_seed
            st.session_state.dataset_manager.generate_dataset(
                dataset_type=dataset_type,
                n_samples=n_samples,
                noise=noise,
                test_size=test_size
            )
            st.session_state.loss_history = []
            st.session_state.train_acc_history = []
            st.session_state.test_acc_history = []
            st.rerun()
    
    # Model Section
    with st.expander("🧠 Model Architecture", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            hidden_units = st.slider("Hidden Units", 1, 20, 5)
            activation = st.selectbox("Activation", ["relu", "tanh", "sigmoid"])
        with col2:
            learning_rate = st.slider("Learning Rate", 0.001, 1.0, 0.01, 0.001, format="%.3f")
            l2_lambda = st.slider("L2 Regularization", 0.0, 0.1, 0.0, 0.001, format="%.3f")
        
        optimizer = st.selectbox("Optimizer", ["sgd", "momentum"])
        if optimizer == "momentum":
            momentum = st.slider("Momentum", 0.0, 0.99, 0.9, 0.01)
        else:
            momentum = 0.9
        
        if st.button("🔧 Initialize Model", type="secondary"):
            st.session_state.model = MLP(
                hidden_units=hidden_units,
                activation=activation,
                learning_rate=learning_rate,
                l2_lambda=l2_lambda,
                optimizer=optimizer,
                momentum=momentum,
                random_seed=random_seed
            )
            st.rerun()
    
    # Training Section
    with st.expander("🚀 Training Controls", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            if st.button("▶️ Start Training", type="primary"):
                st.session_state.training_active = True
                st.rerun()
            
            if st.button("⏸️ Pause Training"):
                st.session_state.training_active = False
                st.rerun()
        
        with col2:
            if st.button("👆 One Epoch"):
                if st.session_state.model is not None:
                    train_one_epoch()
                    st.rerun()
            
            if st.button("🔄 Reset Weights"):
                if st.session_state.model is not None:
                    st.session_state.model.reset_params()
                    st.session_state.loss_history = []
                    st.session_state.train_acc_history = []
                    st.session_state.test_acc_history = []
                    st.rerun()
    
    # Metrics Section
    if st.session_state.loss_history:
        st.markdown("### 📈 Current Metrics")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Loss", f"{st.session_state.loss_history[-1]:.4f}")
            st.metric("Train Accuracy", f"{st.session_state.train_acc_history[-1]:.3f}")
        with col2:
            if st.session_state.test_acc_history:
                st.metric("Test Accuracy", f"{st.session_state.test_acc_history[-1]:.3f}")
            st.metric("Epochs", len(st.session_state.loss_history))
    
    return {
        "dataset_type": dataset_type,
        "n_samples": n_samples,
        "noise": noise,
        "test_size": test_size,
        "random_seed": random_seed,
        "hidden_units": hidden_units,
        "activation": activation,
        "learning_rate": learning_rate,
        "l2_lambda": l2_lambda,
        "optimizer": optimizer,
        "momentum": momentum
    }

def train_one_epoch():
    """Train the model for one epoch."""
    if st.session_state.model is None:
        return
    
    X_train, y_train, X_test, y_test = st.session_state.dataset_manager.get_combined_data()
    
    # Forward pass
    y_pred = st.session_state.model.forward(X_train)
    
    # Backward pass
    gradients = st.session_state.model.backward(y_train)
    
    # Update parameters
    st.session_state.model.update(gradients)
    
    # Compute metrics
    loss = st.session_state.model.compute_loss(X_train, y_train)
    train_acc = compute_accuracy(y_pred, y_train)
    
    # Test accuracy
    test_acc = 0
    if X_test is not None and len(X_test) > 0:
        y_test_pred = st.session_state.model.predict(X_test)
        test_acc = compute_accuracy(y_test_pred, y_test)
    
    # Update history
    st.session_state.loss_history.append(loss)
    st.session_state.train_acc_history.append(train_acc)
    st.session_state.test_acc_history.append(test_acc)

def plot_decision_boundary():
    """Plot decision boundary with beautiful styling."""
    if st.session_state.model is None:
        return None
    
    X_train, y_train, X_test, y_test = st.session_state.dataset_manager.get_combined_data()
    
    # Create figure with better styling
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Generate meshgrid
    x_min, x_max = X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5
    y_min, y_max = X_train[:, 1].min() - 0.5, X_train[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                        np.linspace(y_min, y_max, 100))
    
    # Get predictions
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    Z = st.session_state.model.predict_proba(grid_points)
    Z = Z.reshape(xx.shape)
    
    # Plot decision boundary
    contour = ax.contourf(xx, yy, Z, levels=50, alpha=0.8, cmap='RdYlBu')
    ax.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2)
    
    # Plot training data
    colors = ['#FF6B6B', '#4ECDC4']
    markers = ['o', 's']
    labels = ['Class 0', 'Class 1']
    
    for class_label in [0, 1]:
        mask = y_train.flatten() == class_label
        if np.any(mask):
            ax.scatter(X_train[mask, 0], X_train[mask, 1], 
                      c=colors[class_label], marker=markers[class_label],
                      s=100, alpha=0.8, edgecolors='black', linewidth=1,
                      label=labels[class_label])
    
    # Plot test data
    if X_test is not None and len(X_test) > 0:
        for class_label in [0, 1]:
            mask = y_test.flatten() == class_label
            if np.any(mask):
                ax.scatter(X_test[mask, 0], X_test[mask, 1], 
                          c=colors[class_label], marker=markers[class_label],
                          s=150, alpha=0.6, edgecolors='black', linewidth=2)
    
    ax.set_xlabel('Feature 1', fontsize=12, fontweight='bold')
    ax.set_ylabel('Feature 2', fontsize=12, fontweight='bold')
    ax.set_title('Decision Boundary', fontsize=16, fontweight='bold', pad=20)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_label('Predicted Probability', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    return fig

def plot_learning_curves():
    """Plot beautiful learning curves."""
    if not st.session_state.loss_history:
        return None, None
    
    # Loss curve
    fig_loss, ax_loss = plt.subplots(figsize=(10, 6))
    epochs = range(1, len(st.session_state.loss_history) + 1)
    ax_loss.plot(epochs, st.session_state.loss_history, 'b-', linewidth=3, alpha=0.8)
    ax_loss.fill_between(epochs, st.session_state.loss_history, alpha=0.3, color='blue')
    ax_loss.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax_loss.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax_loss.set_title('Training Loss', fontsize=14, fontweight='bold')
    ax_loss.grid(True, alpha=0.3)
    
    # Accuracy curve
    fig_acc, ax_acc = plt.subplots(figsize=(10, 6))
    ax_acc.plot(epochs, st.session_state.train_acc_history, 'g-', linewidth=3, label='Train', alpha=0.8)
    if st.session_state.test_acc_history:
        ax_acc.plot(epochs, st.session_state.test_acc_history, 'r--', linewidth=3, label='Test', alpha=0.8)
    ax_acc.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax_acc.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax_acc.set_title('Training Accuracy', fontsize=14, fontweight='bold')
    ax_acc.set_ylim(0, 1)
    ax_acc.legend(fontsize=12)
    ax_acc.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig_loss, fig_acc

def main():
    """Main application function."""
    
    # Render sidebar
    config = render_sidebar()
    
    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎮 Playground", "📊 Training", "🔍 Analysis", "📚 Mathematics"
    ])
    
    with tab1:
        st.markdown("### 🎮 Interactive Playground")
        
        if st.session_state.model is None:
            st.info("👈 Please initialize a model in the sidebar to get started!")
            return
        
        # Decision boundary plot
        fig = plot_decision_boundary()
        if fig:
            st.pyplot(fig)
        
        # Dataset info
        if st.session_state.dataset_manager.current_dataset:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Dataset", st.session_state.dataset_manager.current_dataset.upper())
            with col2:
                X_train, y_train, X_test, y_test = st.session_state.dataset_manager.get_combined_data()
                st.metric("Train Samples", len(X_train))
            with col3:
                st.metric("Test Samples", len(X_test))
            with col4:
                st.metric("Hidden Units", st.session_state.model.hidden_units)
    
    with tab2:
        st.markdown("### 📊 Training Progress")
        
        if not st.session_state.loss_history:
            st.info("👈 Start training to see progress!")
            return
        
        # Learning curves
        fig_loss, fig_acc = plot_learning_curves()
        if fig_loss and fig_acc:
            col1, col2 = st.columns(2)
            with col1:
                st.pyplot(fig_loss)
            with col2:
                st.pyplot(fig_acc)
        
        # Training summary
        if len(st.session_state.loss_history) > 1:
            st.markdown("### 📈 Training Summary")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Current Loss", f"{st.session_state.loss_history[-1]:.4f}")
            with col2:
                st.metric("Current Train Acc", f"{st.session_state.train_acc_history[-1]:.3f}")
            with col3:
                if st.session_state.test_acc_history:
                    st.metric("Current Test Acc", f"{st.session_state.test_acc_history[-1]:.3f}")
            with col4:
                st.metric("Epochs Completed", len(st.session_state.loss_history))
    
    with tab3:
        st.markdown("### 🔍 Model Analysis")
        
        if st.session_state.model is None:
            st.info("👈 Please initialize a model first!")
            return
        
        # Weight matrices
        params = st.session_state.model.get_parameters()
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Weight Matrix W1 (Input → Hidden)")
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(params["W1"], cmap='RdBu_r', aspect='auto')
            ax.set_xlabel('Hidden Units')
            ax.set_ylabel('Input Features')
            ax.set_title('W1 Weight Matrix')
            plt.colorbar(im, ax=ax)
            st.pyplot(fig)
        
        with col2:
            st.markdown("#### Weight Matrix W2 (Hidden → Output)")
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(params["W2"], cmap='RdBu_r', aspect='auto')
            ax.set_xlabel('Output Units')
            ax.set_ylabel('Hidden Units')
            ax.set_title('W2 Weight Matrix')
            plt.colorbar(im, ax=ax)
            st.pyplot(fig)
        
        # Parameter statistics
        st.markdown("#### 📊 Parameter Statistics")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("W1 Norm", f"{np.linalg.norm(params['W1']):.3f}")
        with col2:
            st.metric("W2 Norm", f"{np.linalg.norm(params['W2']):.3f}")
        with col3:
            st.metric("b1 Norm", f"{np.linalg.norm(params['b1']):.3f}")
        with col4:
            st.metric("b2 Norm", f"{np.linalg.norm(params['b2']):.3f}")
    
    with tab4:
        st.markdown("### 📚 Mathematical Foundations")
        
        st.markdown("""
        #### Forward Pass
        ```
        z₁ = X W₁ + b₁
        a₁ = φ(z₁)
        z₂ = a₁ W₂ + b₂
        ŷ = σ(z₂)
        ```
        
        #### Loss Function
        ```
        L = -1/N Σ [yᵢ log(ŷᵢ) + (1-yᵢ) log(1-ŷᵢ)] + λ(||W₁||² + ||W₂||²)
        ```
        
        #### Backward Pass
        ```
        ∂L/∂z₂ = ŷ - y
        ∂L/∂W₂ = a₁ᵀ(ŷ - y) + λW₂
        ∂L/∂b₂ = Σ(ŷ - y)
        ∂L/∂a₁ = (ŷ - y) W₂ᵀ
        ∂L/∂z₁ = (∂L/∂a₁) ⊙ φ'(z₁)
        ∂L/∂W₁ = Xᵀ(∂L/∂z₁) + λW₁
        ∂L/∂b₁ = Σ(∂L/∂z₁)
        ```
        """)
        
        # Model info
        if st.session_state.model:
            st.markdown("#### 🧠 Current Model Configuration")
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Hidden Units:** {st.session_state.model.hidden_units}")
                st.write(f"**Activation:** {st.session_state.model.activation_name}")
                st.write(f"**Learning Rate:** {st.session_state.model.learning_rate}")
            with col2:
                st.write(f"**Optimizer:** {st.session_state.model.optimizer_name}")
                st.write(f"**L2 Lambda:** {st.session_state.model.l2_lambda}")
                st.write(f"**Parameters:** {3 * st.session_state.model.hidden_units + 1}")

if __name__ == "__main__":
    main()
