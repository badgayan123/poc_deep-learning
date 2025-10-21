"""
Mathematics explanation module with LaTeX rendering.
Provides comprehensive mathematical explanations for the MLP implementation.
"""

import streamlit as st
import numpy as np
from typing import Dict, Any


def render_forward_pass_math() -> None:
    """Render forward pass mathematics."""
    st.subheader("Forward Pass")
    
    st.markdown("""
    The forward pass computes predictions by propagating input through the network layers.
    """)
    
    st.latex(r"""
    \begin{align}
    z_1 &= X W_1 + \mathbf{1} b_1^T \\
    a_1 &= \phi(z_1) \\
    z_2 &= a_1 W_2 + \mathbf{1} b_2^T \\
    \hat{y} &= \sigma(z_2)
    \end{align}
    """)
    
    st.markdown("""
    **Where:**
    - $X$ is the input matrix of shape $(N, 2)$
    - $W_1$ is the first layer weight matrix of shape $(2, H)$
    - $b_1$ is the first layer bias vector of shape $(H,)$
    - $W_2$ is the second layer weight matrix of shape $(H, 1)$
    - $b_2$ is the second layer bias scalar
    - $\phi$ is the hidden layer activation function
    - $\sigma$ is the sigmoid activation function
    - $H$ is the number of hidden units
    """)


def render_loss_function_math() -> None:
    """Render loss function mathematics."""
    st.subheader("Loss Function")
    
    st.markdown("""
    We use binary cross-entropy loss for binary classification:
    """)
    
    st.latex(r"""
    L = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1-y_i) \log(1-\hat{y}_i) \right]
    """)
    
    st.markdown("""
    **With L2 Regularization:**
    """)
    
    st.latex(r"""
    L_{total} = L + \lambda \left( \sum_{i,j} W_{1,i,j}^2 + \sum_{i,j} W_{2,i,j}^2 \right)
    """)
    
    st.markdown("""
    **Where:**
    - $N$ is the number of samples
    - $y_i$ is the true label for sample $i$
    - $\hat{y}_i$ is the predicted probability for sample $i$
    - $\lambda$ is the L2 regularization strength
    """)


def render_backward_pass_math() -> None:
    """Render backward pass mathematics."""
    st.subheader("Backward Pass (Backpropagation)")
    
    st.markdown("""
    The backward pass computes gradients using the chain rule:
    """)
    
    st.latex(r"""
    \begin{align}
    \frac{\partial L}{\partial z_2} &= \hat{y} - y \\
    \frac{\partial L}{\partial W_2} &= a_1^T (\hat{y} - y) + \lambda W_2 \\
    \frac{\partial L}{\partial b_2} &= \sum_{i=1}^{N} (\hat{y}_i - y_i) \\
    \frac{\partial L}{\partial a_1} &= (\hat{y} - y) W_2^T \\
    \frac{\partial L}{\partial z_1} &= \frac{\partial L}{\partial a_1} \odot \phi'(z_1) \\
    \frac{\partial L}{\partial W_1} &= X^T \frac{\partial L}{\partial z_1} + \lambda W_1 \\
    \frac{\partial L}{\partial b_1} &= \sum_{i=1}^{N} \frac{\partial L}{\partial z_{1,i}}
    \end{align}
    """)
    
    st.markdown("""
    **Where:**
    - $\odot$ denotes element-wise multiplication (Hadamard product)
    - $\phi'(z_1)$ is the derivative of the activation function
    - $\lambda$ is the L2 regularization strength
    """)


def render_activation_functions_math() -> None:
    """Render activation functions mathematics."""
    st.subheader("Activation Functions")
    
    st.markdown("""
    **ReLU (Rectified Linear Unit):**
    """)
    
    st.latex(r"""
    \phi(x) = \max(0, x), \quad \phi'(x) = \begin{cases} 1 & \text{if } x > 0 \\ 0 & \text{if } x \leq 0 \end{cases}
    """)
    
    st.markdown("""
    **Tanh (Hyperbolic Tangent):**
    """)
    
    st.latex(r"""
    \phi(x) = \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}, \quad \phi'(x) = 1 - \tanh^2(x) = \text{sech}^2(x)
    """)
    
    st.markdown("""
    **Sigmoid:**
    """)
    
    st.latex(r"""
    \sigma(x) = \frac{1}{1 + e^{-x}}, \quad \sigma'(x) = \sigma(x)(1 - \sigma(x))
    """)


def render_optimization_math() -> None:
    """Render optimization mathematics."""
    st.subheader("Optimization")
    
    st.markdown("""
    **SGD (Stochastic Gradient Descent):**
    """)
    
    st.latex(r"""
    W_{t+1} = W_t - \alpha \nabla_W L
    """)
    
    st.markdown("""
    **SGD with Momentum:**
    """)
    
    st.latex(r"""
    \begin{align}
    v_{t+1} &= \beta v_t + \alpha \nabla_W L \\
    W_{t+1} &= W_t - v_{t+1}
    \end{align}
    """)
    
    st.markdown("""
    **Where:**
    - $\alpha$ is the learning rate
    - $\beta$ is the momentum coefficient
    - $v_t$ is the velocity at time $t$
    """)


def render_gradient_checking_math() -> None:
    """Render gradient checking mathematics."""
    st.subheader("Gradient Checking")
    
    st.markdown("""
    Gradient checking verifies the correctness of analytical gradients using finite differences:
    """)
    
    st.latex(r"""
    \frac{\partial L}{\partial \theta} \approx \frac{L(\theta + \epsilon) - L(\theta - \epsilon)}{2\epsilon}
    """)
    
    st.markdown("""
    **Relative Error:**
    """)
    
    st.latex(r"""
    \text{Relative Error} = \frac{|\nabla_{\text{analytical}} - \nabla_{\text{numerical}}|}{\max(|\nabla_{\text{analytical}}|, |\nabla_{\text{numerical}}|)}
    """)
    
    st.markdown("""
    **Where:**
    - $\theta$ is a parameter
    - $\epsilon$ is a small step size (typically $10^{-7}$)
    - A relative error $< 10^{-3}$ indicates correct implementation
    """)


def render_architecture_math() -> None:
    """Render architecture mathematics."""
    st.subheader("Network Architecture")
    
    st.markdown("""
    **MLP Architecture:**
    """)
    
    st.latex(r"""
    \text{Input} \rightarrow \text{Hidden Layer} \rightarrow \text{Output Layer}
    """)
    
    st.latex(r"""
    \mathbb{R}^2 \rightarrow \mathbb{R}^H \rightarrow \mathbb{R}^1
    """)
    
    st.markdown("""
    **Parameter Count:**
    """)
    
    st.latex(r"""
    \begin{align}
    \text{Parameters} &= 2H + H + H \cdot 1 + 1 \\
    &= 3H + 1
    \end{align}
    """)
    
    st.markdown("""
    **Where:**
    - $H$ is the number of hidden units
    - $2H$ parameters in $W_1$
    - $H$ parameters in $b_1$
    - $H$ parameters in $W_2$
    - $1$ parameter in $b_2$
    """)


def render_initialization_math() -> None:
    """Render initialization mathematics."""
    st.subheader("Weight Initialization")
    
    st.markdown("""
    **Xavier Initialization:**
    """)
    
    st.latex(r"""
    W \sim \mathcal{N}\left(0, \frac{2}{n_{in} + n_{out}}\right)
    """)
    
    st.markdown("""
    **Where:**
    - $n_{in}$ is the number of input units
    - $n_{out}$ is the number of output units
    - This initialization helps prevent vanishing/exploding gradients
    """)


def render_regularization_math() -> None:
    """Render regularization mathematics."""
    st.subheader("Regularization")
    
    st.markdown("""
    **L2 Regularization (Weight Decay):**
    """)
    
    st.latex(r"""
    R(W) = \lambda \sum_{i,j} W_{i,j}^2
    """)
    
    st.markdown("""
    **Effect on Gradients:**
    """)
    
    st.latex(r"""
    \frac{\partial R}{\partial W} = 2\lambda W
    """)
    
    st.markdown("""
    **Where:**
    - $\lambda$ is the regularization strength
    - L2 regularization encourages smaller weights
    - Helps prevent overfitting
    """)


def render_learning_curves_math() -> None:
    """Render learning curves mathematics."""
    st.subheader("Learning Curves")
    
    st.markdown("""
    **Loss Function:**
    """)
    
    st.latex(r"""
    L_t = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_{i,t}) + (1-y_i) \log(1-\hat{y}_{i,t}) \right]
    """)
    
    st.markdown("""
    **Accuracy:**
    """)
    
    st.latex(r"""
    \text{Accuracy}_t = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}[\hat{y}_{i,t} > 0.5 = y_i]
    """)
    
    st.markdown("""
    **Where:**
    - $t$ is the epoch number
    - $\mathbb{1}[\cdot]$ is the indicator function
    - $\hat{y}_{i,t}$ is the prediction for sample $i$ at epoch $t$
    """)


def render_complete_math_explanation() -> None:
    """Render complete mathematical explanation."""
    st.title("Mathematical Foundations")
    
    render_architecture_math()
    st.divider()
    
    render_initialization_math()
    st.divider()
    
    render_forward_pass_math()
    st.divider()
    
    render_activation_functions_math()
    st.divider()
    
    render_loss_function_math()
    st.divider()
    
    render_backward_pass_math()
    st.divider()
    
    render_optimization_math()
    st.divider()
    
    render_regularization_math()
    st.divider()
    
    render_learning_curves_math()
    st.divider()
    
    render_gradient_checking_math()


def render_gradient_check_results(results: Dict[str, Any]) -> None:
    """Render gradient check results."""
    st.subheader("Gradient Check Results")
    
    if not results:
        st.warning("No gradient check results available. Run gradient check first.")
        return
    
    st.markdown("""
    **Gradient Check Results:**
    """)
    
    # Create results table
    st.markdown("| Parameter | Element | Analytical | Numerical | Relative Error |")
    st.markdown("|-----------|---------|------------|-----------|----------------|")
    
    for param_name, param_results in results.items():
        for element, (analytical, numerical, relative_error) in param_results.items():
            st.markdown(f"| {param_name} | {element} | {analytical:.6f} | {numerical:.6f} | {relative_error:.2e} |")
    
    # Summary
    max_error = max(
        max(relative_error for _, _, relative_error in param_results.values())
        for param_results in results.values()
    )
    
    if max_error < 1e-3:
        st.success(f"✅ Gradient check passed! Maximum relative error: {max_error:.2e}")
    else:
        st.error(f"❌ Gradient check failed! Maximum relative error: {max_error:.2e}")
    
    st.markdown("""
    **Interpretation:**
    - Relative error < 1e-3: Excellent implementation
    - Relative error < 1e-2: Good implementation
    - Relative error >= 1e-2: Check implementation
    """)


def render_parameter_info(model_params: Dict[str, np.ndarray]) -> None:
    """Render parameter information."""
    st.subheader("Model Parameters")
    
    for param_name, param in model_params.items():
        st.markdown(f"**{param_name}:**")
        st.markdown(f"- Shape: {param.shape}")
        st.markdown(f"- Norm: {np.linalg.norm(param):.6f}")
        st.markdown(f"- Min: {np.min(param):.6f}")
        st.markdown(f"- Max: {np.max(param):.6f}")
        st.markdown(f"- Mean: {np.mean(param):.6f}")
        st.markdown(f"- Std: {np.std(param):.6f}")
        st.markdown("---")


def render_training_info(training_info: Dict[str, Any]) -> None:
    """Render training information."""
    st.subheader("Training Information")
    
    if not training_info:
        st.warning("No training information available.")
        return
    
    st.markdown("**Current Status:**")
    st.markdown(f"- Epoch: {training_info.get('epoch', 'N/A')}")
    st.markdown(f"- Loss: {training_info.get('loss', 'N/A'):.6f}")
    st.markdown(f"- Train Accuracy: {training_info.get('train_accuracy', 'N/A'):.3f}")
    st.markdown(f"- Test Accuracy: {training_info.get('test_accuracy', 'N/A'):.3f}")
    
    st.markdown("**Model Configuration:**")
    st.markdown(f"- Hidden Units: {training_info.get('hidden_units', 'N/A')}")
    st.markdown(f"- Activation: {training_info.get('activation', 'N/A')}")
    st.markdown(f"- Learning Rate: {training_info.get('learning_rate', 'N/A')}")
    st.markdown(f"- Optimizer: {training_info.get('optimizer', 'N/A')}")
    st.markdown(f"- L2 Lambda: {training_info.get('l2_lambda', 'N/A')}")
    
    if training_info.get('momentum'):
        st.markdown(f"- Momentum: {training_info.get('momentum', 'N/A')}")
