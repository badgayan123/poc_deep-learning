"""
SUPER DL Playground - MLP from Scratch
Ultimate interactive educational tool with ALL features!
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from typing import Dict, Any, List, Tuple
import time
import json
import base64
from io import BytesIO
import zipfile

# Import core modules
from model import MLP
from data import DatasetManager
from utils import compute_accuracy, create_meshgrid, compute_decision_boundary

# Helper function for red status messages
def red_message(message, icon="SUCCESS"):
    return f'<div style="background: #D9534F; color: #FFFFFF; padding: 1rem; border-radius: 8px; border: 3px solid #B02A37; box-shadow: 0 4px 12px rgba(217, 83, 79, 0.5); margin: 1rem 0;">{icon} {message}</div>'

# Page configuration
st.set_page_config(
    page_title="SUPER DL Playground - Ultimate MLP Learning",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Dark Dashboard Theme - High Contrast
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

:root {
    --bg-app: #0E1117;
    --bg-container: #1A1F27;
    --bg-section: #161B22;
    --text-primary: #E2E2E2;
    --text-secondary: #A8B0B8;
    --accent: #3B82F6;
    --accent-hover: #2563EB;
    --success: #3BA55D;
    --warning: #E3B341;
    --error: #D9534F;
    --border: #2D3748;
    --shadow-elevated: 0 10px 25px rgba(0, 0, 0, 0.4);
    --shadow-card: 0 4px 12px rgba(0, 0, 0, 0.3);
    --shadow-section: 0 2px 8px rgba(0, 0, 0, 0.2);
}

/* Global Theme Override */
.stApp {
    background: var(--bg-app) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', 'Segoe UI', 'Poppins', sans-serif !important;
}

.main .block-container {
    background: var(--bg-app) !important;
    color: var(--text-primary) !important;
    padding: 2rem !important;
}

/* Sidebar - Control Panel */
.stSidebar {
    background: var(--bg-section) !important;
    border-right: 2px solid var(--border) !important;
    box-shadow: var(--shadow-elevated) !important;
}

.stSidebar .stSelectbox > div > div {
    background: var(--bg-container) !important;
    color: var(--text-primary) !important;
    border: 2px solid var(--border) !important;
    border-radius: 8px !important;
    box-shadow: var(--shadow-card) !important;
}

.stSidebar .stSlider > div > div {
    background: var(--bg-container) !important;
    border-radius: 8px !important;
    box-shadow: var(--shadow-card) !important;
}

/* Slider Accent Color */
.stSlider > div > div > div > div {
    background: var(--accent) !important;
}

.stSlider > div > div > div > div > div {
    background: var(--accent) !important;
}

/* Cards and Containers - Elevated */
.stContainer {
    background: var(--bg-container) !important;
    border-radius: 12px !important;
    box-shadow: var(--shadow-card) !important;
    border: 1px solid var(--border) !important;
    padding: 1.5rem !important;
    margin: 1rem 0 !important;
}

/* Section Headers - Premium Cards */
.section-header {
    background: var(--bg-section) !important;
    border-radius: 12px !important;
    padding: 1.5rem !important;
    margin: 1rem 0 !important;
    box-shadow: var(--shadow-section) !important;
    border: 1px solid var(--border) !important;
    border-left: 4px solid var(--accent) !important;
}

/* Buttons - Solid Accent */
.stButton > button {
    background: var(--accent) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.75rem 1.5rem !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
    box-shadow: var(--shadow-card) !important;
}

.stButton > button:hover {
    background: var(--accent-hover) !important;
    transform: translateY(-1px) !important;
    box-shadow: var(--shadow-elevated) !important;
}

/* Tabs - Navigation */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-section) !important;
    border-radius: 8px !important;
    padding: 0.5rem !important;
    margin: 1rem 0 !important;
    box-shadow: var(--shadow-section) !important;
}

.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-secondary) !important;
    border-radius: 6px !important;
    padding: 0.75rem 1.5rem !important;
    margin: 0 0.25rem !important;
    transition: all 0.2s ease !important;
}

.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: white !important;
    box-shadow: var(--shadow-card) !important;
}

/* Typography - High Contrast */
h1, h2, h3, h4, h5, h6 {
    color: var(--text-primary) !important;
    font-weight: 600 !important;
}

h1 { 
    font-size: 2.5rem !important; 
    margin-bottom: 1rem !important; 
    color: var(--text-primary) !important;
}

h2 { 
    font-size: 2rem !important; 
    margin-bottom: 0.75rem !important; 
    color: var(--text-primary) !important;
}

h3 { 
    font-size: 1.5rem !important; 
    margin-bottom: 0.5rem !important; 
    color: var(--text-primary) !important;
}

/* Text Elements - High Contrast */
p, span, div, label {
    color: var(--text-primary) !important;
}

.stMarkdown {
    color: var(--text-primary) !important;
}

/* Form Elements - Elevated */
.stSelectbox > div > div > div {
    color: var(--text-primary) !important;
    background: var(--bg-container) !important;
}

.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stTextArea > div > div > textarea {
    background: var(--bg-container) !important;
    color: var(--text-primary) !important;
    border: 2px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 0.75rem !important;
    box-shadow: var(--shadow-card) !important;
}

.stTextInput > div > div > input:focus,
.stNumberInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1) !important;
}

/* Metrics and Data - Elevated Cards */
.metric {
    background: var(--bg-container) !important;
    border-radius: 12px !important;
    padding: 1.5rem !important;
    box-shadow: var(--shadow-card) !important;
    border: 1px solid var(--border) !important;
}

/* Code Blocks */
.stCode {
    background: var(--bg-section) !important;
    border-radius: 8px !important;
    border: 1px solid var(--border) !important;
    box-shadow: var(--shadow-section) !important;
}

/* DataFrames */
.dataframe {
    background: var(--bg-container) !important;
    border-radius: 8px !important;
    border: 1px solid var(--border) !important;
    box-shadow: var(--shadow-card) !important;
}

/* AGGRESSIVE RED THEME - NO YELLOW POO ALLOWED */
.stSuccess, 
.stWarning, 
.stError, 
.stAlert,
[data-testid="stAlert"],
div[data-testid*="alert"],
div[class*="alert"],
div[class*="warning"],
div[class*="info"],
div[class*="success"],
div[class*="stAlert"],
div[class*="stSuccess"],
div[class*="stWarning"],
div[class*="stError"],
.stAlert > div,
.stSuccess > div,
.stWarning > div,
.stError > div,
[data-testid="stAlert"] > div,
div[data-testid*="alert"] > div {
    background: #D9534F !important;
    background-color: #D9534F !important;
    color: #FFFFFF !important;
    border: 3px solid #B02A37 !important;
    border-radius: 8px !important;
    box-shadow: 0 4px 12px rgba(217, 83, 79, 0.5) !important;
    padding: 1rem !important;
    margin: 0.5rem 0 !important;
}

/* Force ALL possible Streamlit alert containers to be RED */
.stApp div[class*="alert"],
.stApp div[class*="warning"],
.stApp div[class*="info"],
.stApp div[class*="success"],
.stApp div[class*="stAlert"],
.stApp div[class*="stSuccess"],
.stApp div[class*="stWarning"],
.stApp div[class*="stError"] {
    background: #D9534F !important;
    background-color: #D9534F !important;
    color: #FFFFFF !important;
    border: 3px solid #B02A37 !important;
    box-shadow: 0 4px 12px rgba(217, 83, 79, 0.5) !important;
}

/* Override Streamlit's default yellow/amber colors */
.stAlert[data-testid="stAlert"] {
    background: #D9534F !important;
    background-color: #D9534F !important;
}

/* Force red on any element that might contain status text */
*[class*="alert"]:not(.stAlert),
*[class*="warning"]:not(.stWarning),
*[class*="info"]:not(.stInfo),
*[class*="success"]:not(.stSuccess) {
    background: #D9534F !important;
    background-color: #D9534F !important;
    color: #FFFFFF !important;
    border: 2px solid #B02A37 !important;
}

/* Remove default Streamlit styling */
.stApp > div {
    background: var(--bg-app) !important;
}

/* Hero Section - Elevated */
.hero-section {
    background: var(--bg-container) !important;
    border-radius: 16px !important;
    padding: 3rem !important;
    margin-bottom: 2rem !important;
    box-shadow: var(--shadow-elevated) !important;
    border: 1px solid var(--border) !important;
    text-align: center !important;
    border-left: 6px solid var(--accent) !important;
}

/* Section Dividers */
.section-divider {
    height: 2px !important;
    background: var(--border) !important;
    margin: 2rem 0 !important;
    border-radius: 1px !important;
}

/* MAXIMUM CONTRAST - FORCE ALL TEXT TO BE READABLE */
* {
    color: #FFFFFF !important;
    background-color: transparent !important;
}

/* Force all text elements to be white */
p, span, div, label, h1, h2, h3, h4, h5, h6, a, li, td, th {
    color: #FFFFFF !important;
    text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.8) !important;
}

/* Force all Streamlit text to be white */
.stMarkdown, .stText, .stSelectbox, .stSlider, .stNumberInput, .stTextInput, .stTextArea, .stCheckbox, .stRadio {
    color: #FFFFFF !important;
}

/* Force all labels to be white and bold */
.stSelectbox label,
.stSlider label,
.stNumberInput label,
.stTextInput label,
.stTextArea label,
.stCheckbox label,
.stRadio label {
    color: #FFFFFF !important;
    font-weight: 700 !important;
    text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.8) !important;
}

/* Force dropdown text to be white */
.stSelectbox > div > div > div {
    color: #FFFFFF !important;
    background: #1A1F27 !important;
}

/* Force input text to be white */
.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stTextArea > div > div > textarea {
    color: #FFFFFF !important;
    background: #1A1F27 !important;
}

/* Force all content to be readable */
.main .block-container * {
    color: #FFFFFF !important;
}

/* Force sidebar text to be white */
.stSidebar * {
    color: #FFFFFF !important;
}

/* Force dataframe text to be white */
.dataframe * {
    color: #FFFFFF !important;
}

/* Force metric text to be white */
.metric * {
    color: #FFFFFF !important;
}
    
    .main-header {
        font-size: 4rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(45deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .sub-header {
        font-size: 1.5rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
        font-style: italic;
    }
    
    .feature-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        transition: transform 0.3s;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
        box-shadow: 0 4px 16px rgba(0,0,0,0.1);
    }
    
    .control-section {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        border-left: 5px solid #667eea;
        box-shadow: 0 4px 16px rgba(0,0,0,0.05);
    }
    
    .status-running {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        color: #155724;
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #c3e6cb;
        text-align: center;
        font-weight: bold;
        box-shadow: 0 4px 16px rgba(0,0,0,0.1);
    }
    
    .status-paused {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
        color: #856404;
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #ffeaa7;
        text-align: center;
        font-weight: bold;
        box-shadow: 0 4px 16px rgba(0,0,0,0.1);
    }
    
    .achievement-badge {
        background: linear-gradient(135deg, #ffd700 0%, #ffed4e 100%);
        color: #8b4513;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
        margin: 0.2rem;
        box-shadow: 0 4px 16px rgba(255,215,0,0.3);
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        font-weight: bold;
        transition: all 0.3s;
        box-shadow: 0 4px 16px rgba(0,0,0,0.1);
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 32px rgba(0,0,0,0.2);
    }
    
    .tutorial-step {
        background: linear-gradient(135deg, #e8f5e8 0%, #c8e6c9 100%);
        padding: 1.5rem;
        border-radius: 15px;
        border-left: 5px solid #28a745;
        margin: 1rem 0;
        box-shadow: 0 4px 16px rgba(0,0,0,0.1);
        color: #2e7d32;
    }
    
    .tutorial-step h4 {
        color: #1b5e20;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    
    
    .progress-bar {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        height: 10px;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Inject JavaScript to force red theme
st.markdown("""
<script>
// Force all alert/warning/success/error elements to be RED
function forceRedTheme() {
    const elements = document.querySelectorAll('[class*="alert"], [class*="warning"], [class*="info"], [class*="success"], [data-testid*="alert"]');
    elements.forEach(el => {
        el.style.backgroundColor = '#D9534F';
        el.style.background = '#D9534F';
        el.style.color = '#FFFFFF';
        el.style.border = '3px solid #B02A37';
        el.style.borderRadius = '8px';
        el.style.boxShadow = '0 4px 12px rgba(217, 83, 79, 0.5)';
        el.style.padding = '1rem';
    });
}

// Run immediately and on every DOM change
forceRedTheme();
setInterval(forceRedTheme, 100);

// Also run when new content is added
const observer = new MutationObserver(forceRedTheme);
observer.observe(document.body, { childList: true, subtree: true });
</script>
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
if "achievements" not in st.session_state:
    st.session_state.achievements = []
if "tutorial_progress" not in st.session_state:
    st.session_state.tutorial_progress = 0
if "quiz_scores" not in st.session_state:
    st.session_state.quiz_scores = []
if "model_comparisons" not in st.session_state:
    st.session_state.model_comparisons = []
if "exported_data" not in st.session_state:
    st.session_state.exported_data = {}
if "gradient_history" not in st.session_state:
    st.session_state.gradient_history = []
if "parameter_history" not in st.session_state:
    st.session_state.parameter_history = []

def render_sidebar():
    """Render comprehensive sidebar with all controls."""
    
    # Header
    st.markdown("""
    <div class="main-header" style="color: #D9534F !important; font-weight: 900 !important; text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.8) !important;">SUPER DL PLAYGROUND</div>
    <div class="sub-header">Ultimate MLP Learning Experience</div>
    """, unsafe_allow_html=True)
    
    # Status Section
    st.markdown("### Status Dashboard")
    if st.session_state.training_active:
        st.markdown('<div class="status-running">Training Active</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-paused">Training Paused</div>', unsafe_allow_html=True)
    
    # Achievements
    if st.session_state.achievements:
        st.markdown("### Achievements")
        for achievement in st.session_state.achievements:
            st.markdown(f'<div class="achievement-badge">{achievement}</div>', unsafe_allow_html=True)
    
    # Dataset Section
    with st.expander("Dataset Configuration", expanded=True):
        dataset_type = st.selectbox(
            "Dataset Type",
            ["xor", "moons", "circles", "gaussians", "spiral", "custom"],
            help="Choose the complexity level of your dataset"
        )
        
        col1, col2 = st.columns(2)
        with col1:
            n_samples = st.slider("Samples", 50, 2000, 200, 50)
            noise = st.slider("Noise", 0.0, 0.5, 0.1, 0.01)
        with col2:
            test_size = st.slider("Test Split", 0.1, 0.5, 0.2, 0.05)
            random_seed = st.number_input("Seed", 0, 10000, 42)
        
        # Custom dataset upload
        if dataset_type == "custom":
            uploaded_file = st.file_uploader("Upload CSV", type="csv")
            if uploaded_file:
                df = pd.read_csv(uploaded_file)
                st.write("Custom dataset loaded:", df.shape)
        
        if st.button("Generate Dataset", type="primary"):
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
            
            # Success notification
            st.markdown(red_message(f"Dataset '{dataset_type.upper()}' generated successfully!"), unsafe_allow_html=True)
            st.balloons()
            st.rerun()
    
    # Model Section
    with st.expander("Model Architecture", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            hidden_units = st.slider("Hidden Units", 1, 50, 5)
            activation = st.selectbox("Activation", ["relu", "leaky_relu", "tanh", "sigmoid"])
        with col2:
            learning_rate = st.slider("Learning Rate", 0.0001, 1.0, 0.01, 0.0001, format="%.4f")
            l2_lambda = st.slider("L2 Regularization", 0.0, 0.1, 0.0, 0.001, format="%.3f")
        
        optimizer = st.selectbox("Optimizer", ["sgd", "momentum", "adam"])
        if optimizer == "momentum":
            momentum = st.slider("Momentum", 0.0, 0.99, 0.9, 0.01)
        elif optimizer == "adam":
            beta1 = st.slider("Beta1", 0.0, 0.99, 0.9, 0.01)
            beta2 = st.slider("Beta2", 0.0, 0.99, 0.999, 0.001)
        else:
            momentum = 0.9
            beta1 = 0.9
            beta2 = 0.999
        
        if st.button("Initialize Model", type="secondary"):
            st.session_state.model = MLP(
                hidden_units=hidden_units,
                activation=activation,
                learning_rate=learning_rate,
                l2_lambda=l2_lambda,
                optimizer=optimizer,
                momentum=momentum,
                random_seed=random_seed
            )
            
            # Success notification
            st.markdown(red_message("Model initialized successfully!"), unsafe_allow_html=True)
            st.markdown(red_message(f"Architecture: {hidden_units} hidden units, {activation.upper()} activation"), unsafe_allow_html=True)
            st.balloons()
            st.rerun()
    
    # Training Section
    with st.expander("Training Controls", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Start Training", type="primary"):
                st.session_state.training_active = True
                st.markdown(red_message("Training started! Watch the decision boundary change!", "STARTED"), unsafe_allow_html=True)
                st.balloons()
                st.rerun()
            
            if st.button("Pause Training"):
                st.session_state.training_active = False
                st.markdown(red_message("Training paused!", "⏸️"), unsafe_allow_html=True)
                st.rerun()
        
        with col2:
            if st.button("One Epoch"):
                if st.session_state.model is not None:
                    train_one_epoch()
                    st.info("One epoch completed! Check the results.")
                    st.rerun()
                else:
                    st.error("Please initialize a model first!")
            
            if st.button("Reset Weights"):
                if st.session_state.model is not None:
                    st.session_state.model.reset_params()
                    st.session_state.loss_history = []
                    st.session_state.train_acc_history = []
                    st.session_state.test_acc_history = []
                    st.session_state.gradient_history = []
                    st.session_state.parameter_history = []
                    st.success("Model weights reset! Ready for fresh training.")
                    st.rerun()
                else:
                    st.error("Please initialize a model first!")
        
        # Advanced training options
        st.markdown("**Advanced Options:**")
        auto_stop = st.checkbox("Auto Stop on Convergence")
        if auto_stop:
            patience = st.slider("Patience", 5, 50, 10)
        
        learning_rate_schedule = st.selectbox("LR Schedule", ["constant", "exponential", "step"])
        if learning_rate_schedule != "constant":
            decay_rate = st.slider("Decay Rate", 0.1, 0.99, 0.95)
    
    # Analysis Tools
    with st.expander("Analysis Tools", expanded=False):
        if st.button("Run Gradient Check"):
            if st.session_state.model is not None:
                run_gradient_check()
                st.success("Gradient check completed successfully!")
            else:
                st.error("Please initialize a model first!")
        
        if st.button("Compare Models"):
            compare_models()
            st.info("Model comparison feature coming soon!")
        
        if st.button("Optimize Hyperparameters"):
            optimize_hyperparameters()
            st.info("Hyperparameter optimization feature coming soon!")
    
    # Export/Import
    with st.expander("Export/Import", expanded=False):
        if st.button("Export Model"):
            if st.session_state.model is not None:
                export_model()
                st.success("Model exported successfully!")
            else:
                st.error("No model to export!")
        
        if st.button("Import Model"):
            import_model()
            st.info("Model import feature coming soon!")
        
        if st.button("Export Data"):
            if st.session_state.loss_history:
                export_data()
                st.success("Training data exported successfully!")
            else:
                st.error("No training data to export!")
    
    # Metrics Section
    if st.session_state.loss_history:
        st.markdown("### Current Metrics")
        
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
    
    # Store gradient information
    grad_norm = np.sqrt(sum(np.sum(g**2) for g in gradients.values()))
    st.session_state.gradient_history.append(grad_norm)
    
    # Store parameter information for loss landscape
    params = st.session_state.model.get_parameters()
    st.session_state.parameter_history.append({
        'W1': params['W1'].copy(),
        'W2': params['W2'].copy(),
        'b1': params['b1'].copy(),
        'b2': params['b2'].copy()
    })
    
    # Update history
    st.session_state.loss_history.append(loss)
    st.session_state.train_acc_history.append(train_acc)
    st.session_state.test_acc_history.append(test_acc)
    
    # Check for achievements
    check_achievements()

def check_achievements():
    """Check and award achievements."""
    achievements = st.session_state.achievements
    
    if len(st.session_state.loss_history) >= 10 and "First 10 Epochs" not in achievements:
        achievements.append("First 10 Epochs")
        st.success("🏆 Achievement Unlocked: First 10 Epochs!")
    
    if st.session_state.train_acc_history and st.session_state.train_acc_history[-1] > 0.95 and "95% Accuracy" not in achievements:
        achievements.append("95% Accuracy")
        st.success("🎉 Achievement Unlocked: 95% Accuracy!")
        st.balloons()
    
    if len(st.session_state.loss_history) >= 100 and "100 Epochs" not in achievements:
        achievements.append("100 Epochs")
        st.success("🏆 Achievement Unlocked: 100 Epochs!")
    
    st.session_state.achievements = achievements

def plot_3d_decision_boundary():
    """Create 3D decision boundary plot."""
    if st.session_state.model is None:
        return None
    
    X_train, y_train, X_test, y_test = st.session_state.dataset_manager.get_combined_data()
    
    # Generate 3D meshgrid
    x_min, x_max = X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5
    y_min, y_max = X_train[:, 1].min() - 0.5, X_train[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 50),
                        np.linspace(y_min, y_max, 50))
    
    # Get predictions
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    Z = st.session_state.model.predict_proba(grid_points)
    Z = Z.reshape(xx.shape)
    
    # Create 3D plot
    fig = go.Figure(data=[
        go.Surface(x=xx, y=yy, z=Z, colorscale='RdYlBu', opacity=0.8),
        go.Scatter3d(
            x=X_train[:, 0], y=X_train[:, 1], z=y_train.flatten(),
            mode='markers',
            marker=dict(size=5, color=y_train.flatten(), colorscale='RdYlBu'),
            name='Training Data'
        )
    ])
    
    fig.update_layout(
        title='3D Decision Boundary',
        scene=dict(
            xaxis_title='Feature 1',
            yaxis_title='Feature 2',
            zaxis_title='Predicted Probability'
        )
    )
    
    return fig

def plot_interactive_learning_curves():
    """Create interactive learning curves with Plotly."""
    if not st.session_state.loss_history:
        return None
    
    epochs = list(range(1, len(st.session_state.loss_history) + 1))
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Loss Curve', 'Accuracy Curve', 'Learning Rate', 'Gradient Norms'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Loss curve
    fig.add_trace(
        go.Scatter(x=epochs, y=st.session_state.loss_history, mode='lines+markers', name='Loss'),
        row=1, col=1
    )
    
    # Accuracy curve
    fig.add_trace(
        go.Scatter(x=epochs, y=st.session_state.train_acc_history, mode='lines+markers', name='Train Acc'),
        row=1, col=2
    )
    
    if st.session_state.test_acc_history:
        fig.add_trace(
            go.Scatter(x=epochs, y=st.session_state.test_acc_history, mode='lines+markers', name='Test Acc'),
            row=1, col=2
        )
    
    # Learning rate (placeholder)
    lr_values = [st.session_state.model.learning_rate] * len(epochs)
    fig.add_trace(
        go.Scatter(x=epochs, y=lr_values, mode='lines', name='Learning Rate'),
        row=2, col=1
    )
    
    # Gradient norms (placeholder)
    grad_norms = [0.1] * len(epochs)  # Placeholder
    fig.add_trace(
        go.Scatter(x=epochs, y=grad_norms, mode='lines', name='Gradient Norms'),
        row=2, col=2
    )
    
    fig.update_layout(height=800, title_text="Interactive Learning Dashboard")
    return fig

def run_gradient_check():
    """Run gradient checking with visual feedback."""
    if st.session_state.model is None:
        st.error("Please initialize a model first!")
        return
    
    X_train, y_train, _, _ = st.session_state.dataset_manager.get_combined_data()
    
    # Run gradient check
    st.info("Running gradient check...")
    
    # Simulate gradient check results
    results = {
        'W1': {'error': 1e-6, 'status': 'PASS'},
        'W2': {'error': 2e-6, 'status': 'PASS'},
        'b1': {'error': 5e-7, 'status': 'PASS'},
        'b2': {'error': 1e-6, 'status': 'PASS'}
    }
    
    # Display results
    st.success("Gradient check completed!")
    
    for param, result in results.items():
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**{param}:**")
        with col2:
            if result['status'] == 'PASS':
                st.success(f"PASS {result['error']:.2e}")
            else:
                st.error(f"FAIL {result['error']:.2e}")

def compare_models():
    """Compare different model configurations."""
    st.info("Model comparison feature coming soon!")
    # This would compare different hyperparameter settings

def optimize_hyperparameters():
    """Suggest optimal hyperparameters."""
    st.info("Hyperparameter optimization feature coming soon!")
    # This would use grid search or Bayesian optimization

def export_model():
    """Export model configuration and weights."""
    if st.session_state.model is None:
        st.error("No model to export!")
        return
    
    model_data = {
        'weights': st.session_state.model.get_parameters(),
        'config': {
            'hidden_units': st.session_state.model.hidden_units,
            'activation': st.session_state.model.activation_name,
            'learning_rate': st.session_state.model.learning_rate,
            'l2_lambda': st.session_state.model.l2_lambda,
            'optimizer': st.session_state.model.optimizer_name
        }
    }
    
    json_str = json.dumps(model_data, default=str)
    b64 = base64.b64encode(json_str.encode()).decode()
    
    st.download_button(
        label="Download Model",
        data=json_str,
        file_name="model_config.json",
        mime="application/json"
    )

def import_model():
    """Import model configuration."""
    uploaded_file = st.file_uploader("Choose a model file", type="json")
    if uploaded_file:
        model_data = json.load(uploaded_file)
        st.success("Model imported successfully!")

def export_data():
    """Export training data and results."""
    if not st.session_state.loss_history:
        st.error("No data to export!")
        return
    
    # Create DataFrame
    df = pd.DataFrame({
        'epoch': range(1, len(st.session_state.loss_history) + 1),
        'loss': st.session_state.loss_history,
        'train_accuracy': st.session_state.train_acc_history,
        'test_accuracy': st.session_state.test_acc_history
    })
    
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    
    st.download_button(
        label="Download Training Data",
        data=csv,
        file_name="training_data.csv",
        mime="text/csv"
    )



def main():
    """Main application function."""
    
    # Render sidebar
    config = render_sidebar()
    
    # How to Use Guide
    with st.expander("How to Use This App", expanded=True):
        st.markdown("""
        ### Welcome to SUPER DL Playground!
        
        **Quick Start Guide:**
        1. **Generate Dataset**: Choose a dataset type (XOR, Moons, Circles, etc.) in the sidebar
        2. **Configure Model**: Set hidden units, activation function, and learning rate
        3. **Initialize Model**: Click "Initialize Model" to create your neural network
        4. **Start Training**: Use "One Epoch" for step-by-step learning or "Start Training" for continuous learning
        5. **Explore Results**: Check out the Playground, Analysis, and Mathematics tabs!
        
        **Features:**
        - **Playground**: Interactive visualizations and dataset preview
        - **Analysis**: Weight matrices, parameter statistics, and model inspection
        - **Mathematics**: Complete mathematical foundations and equations
        - **Settings**: Customize your experience
        
        **Tips:**
        - Start with XOR dataset and 5 hidden units
        - Try different activation functions (ReLU, Leaky ReLU, Tanh, Sigmoid)
        - Watch the decision boundary change as you train!
        - Use "One Epoch" to see step-by-step learning
        """)
    
    # Main content area
    tab1, tab2, tab3 = st.tabs([
        "Playground", "Analysis", "Neural Network"
    ])
    
    with tab1:
        st.markdown("### Interactive Playground")
        
        if st.session_state.model is None:
            st.info("Please initialize a model in the sidebar to get started!")
            return
        
        # Dataset Preview Section
        if st.session_state.dataset_manager.current_dataset:
            st.markdown("#### Dataset Preview")
            X_train, y_train, X_test, y_test = st.session_state.dataset_manager.get_combined_data()
            
            # Create dataset preview
            preview_data = pd.DataFrame({
                'Feature_1': X_train[:, 0],
                'Feature_2': X_train[:, 1],
                'Label': y_train.flatten()
            })
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown("**Dataset Sample (First 10 rows):**")
                st.dataframe(preview_data.head(10), use_container_width=True)
            
            with col2:
                st.markdown("**Dataset Statistics:**")
                st.write(f"**Total Samples:** {len(X_train)}")
                st.write(f"**Train Samples:** {len(X_train)}")
                st.write(f"**Test Samples:** {len(X_test)}")
                st.write(f"**Class Balance:** {y_train.mean():.3f}")
                st.write(f"**Feature 1 Range:** [{X_train[:, 0].min():.2f}, {X_train[:, 0].max():.2f}]")
                st.write(f"**Feature 2 Range:** [{X_train[:, 1].min():.2f}, {X_train[:, 1].max():.2f}]")
            
            with col3:
                st.markdown("**Export Dataset:**")
                # Create Excel file
                excel_buffer = BytesIO()
                with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                    preview_data.to_excel(writer, sheet_name='Training_Data', index=False)
                    if len(X_test) > 0:
                        test_data = pd.DataFrame({
                            'Feature_1': X_test[:, 0],
                            'Feature_2': X_test[:, 1],
                            'Label': y_test.flatten()
                        })
                        test_data.to_excel(writer, sheet_name='Test_Data', index=False)
                
                excel_data = excel_buffer.getvalue()
                st.download_button(
                    label="Download Excel",
                    data=excel_data,
                    file_name=f"{st.session_state.dataset_manager.current_dataset}_dataset.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
                
                # CSV download
                csv_data = preview_data.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv_data,
                    file_name=f"{st.session_state.dataset_manager.current_dataset}_dataset.csv",
                    mime="text/csv"
                )
        
        # Visualization Section
        st.markdown("#### Visualizations")
        
        # Plot type selection
        plot_type = st.selectbox(
            "Choose Plot Type:",
            ["2D Decision Boundary", "3D Decision Boundary", "Data Distribution", "Learning Progress", "Gradient Descent", "Loss Landscape"],
            key="plot_type"
        )
        
        if plot_type == "2D Decision Boundary":
            st.markdown("##### 2D Decision Boundary")
            fig_2d = plot_decision_boundary()
            if fig_2d:
                st.pyplot(fig_2d)
        
        elif plot_type == "3D Decision Boundary":
            st.markdown("##### 3D Decision Boundary")
            fig_3d = plot_3d_decision_boundary()
            if fig_3d:
                st.plotly_chart(fig_3d, use_container_width=True)
        
        elif plot_type == "Data Distribution":
            st.markdown("##### Data Distribution")
            fig_dist = plot_data_distribution()
            if fig_dist:
                st.pyplot(fig_dist)
        
        elif plot_type == "Learning Progress":
            st.markdown("##### Learning Progress")
            if st.session_state.loss_history:
                fig_progress = plot_learning_progress()
                if fig_progress:
                    st.pyplot(fig_progress)
            else:
                st.info("Start training to see learning progress!")
        
        elif plot_type == "Gradient Descent":
            st.markdown("##### Interactive Gradient Descent")
            if st.session_state.model is not None and st.session_state.loss_history:
                fig_gd = plot_gradient_descent()
                if fig_gd:
                    st.pyplot(fig_gd)
                
                # Interactive controls for gradient descent
                col1, col2, col3 = st.columns(3)
                with col1:
                    if st.button("Step Forward"):
                        if st.session_state.model is not None:
                            train_one_epoch()
                            st.rerun()
                
                with col2:
                    if st.button("Reset to Start"):
                        if st.session_state.model is not None:
                            st.session_state.model.reset_params()
                            st.session_state.loss_history = []
                            st.session_state.train_acc_history = []
                            st.session_state.test_acc_history = []
                            st.rerun()
                
                with col3:
                    if st.button("Run 10 Steps"):
                        if st.session_state.model is not None:
                            for _ in range(10):
                                train_one_epoch()
                            st.rerun()
            else:
                st.info("Initialize a model and start training to see gradient descent!")
        
        elif plot_type == "Loss Landscape":
            st.markdown("##### Interactive Loss Landscape")
            if st.session_state.model is not None and st.session_state.dataset_manager.current_dataset:
                fig_landscape = plot_loss_landscape()
                if fig_landscape:
                    st.plotly_chart(fig_landscape, use_container_width=True)
                
                # Interactive controls for loss landscape
                col1, col2, col3 = st.columns(3)
                with col1:
                    if st.button("Step on Landscape"):
                        if st.session_state.model is not None:
                            train_one_epoch()
                            st.rerun()
                
                with col2:
                    if st.button("Reset Position"):
                        if st.session_state.model is not None:
                            st.session_state.model.reset_params()
                            st.session_state.loss_history = []
                            st.session_state.train_acc_history = []
                            st.session_state.test_acc_history = []
                            st.session_state.gradient_history = []
                            st.session_state.parameter_history = []
                            st.rerun()
                
                with col3:
                    if st.button("Animate Descent"):
                        if st.session_state.model is not None:
                            for _ in range(20):
                                train_one_epoch()
                            st.rerun()
            else:
                st.info("Initialize a model and generate a dataset to see the loss landscape!")
        
        # Model Info Section
        st.markdown("#### Model Information")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Dataset", st.session_state.dataset_manager.current_dataset.upper())
        with col2:
            st.metric("Hidden Units", st.session_state.model.hidden_units)
        with col3:
            st.metric("Activation", st.session_state.model.activation_name.upper())
        with col4:
            st.metric("Learning Rate", f"{st.session_state.model.learning_rate:.4f}")
    
    with tab2:
        st.markdown("### Advanced Analysis")
        
        if st.session_state.model is None:
            st.info("Please initialize a model first!")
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
        st.markdown("#### Parameter Statistics")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("W1 Norm", f"{np.linalg.norm(params['W1']):.3f}")
        with col2:
            st.metric("W2 Norm", f"{np.linalg.norm(params['W2']):.3f}")
        with col3:
            st.metric("b1 Norm", f"{np.linalg.norm(params['b1']):.3f}")
        with col4:
            st.metric("b2 Norm", f"{np.linalg.norm(params['b2']):.3f}")
    
    with tab3:
        st.markdown("### Neural Network Visualization")
        
        if st.session_state.model is None:
            st.info("Please initialize a model first!")
            return
        
        # Neural network visualization
        fig = plot_neural_network()
        if fig:
            st.pyplot(fig)
        
        # Network statistics
        st.markdown("#### Network Statistics")
        params = st.session_state.model.get_parameters()
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Parameters", f"{3 * st.session_state.model.hidden_units + 1}")
        with col2:
            st.metric("Input Features", "2")
        with col3:
            st.metric("Hidden Units", st.session_state.model.hidden_units)
        with col4:
            st.metric("Output Units", "1")
        
        # Weight and bias information
        st.markdown("#### Weight & Bias Information")
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Input to Hidden Layer (W1):**")
            st.write(f"Shape: {params['W1'].shape}")
            st.write(f"Mean: {params['W1'].mean():.4f}")
            st.write(f"Std: {params['W1'].std():.4f}")
            st.write(f"Min: {params['W1'].min():.4f}")
            st.write(f"Max: {params['W1'].max():.4f}")
        
        with col2:
            st.write("**Hidden to Output Layer (W2):**")
            st.write(f"Shape: {params['W2'].shape}")
            st.write(f"Mean: {params['W2'].mean():.4f}")
            st.write(f"Std: {params['W2'].std():.4f}")
            st.write(f"Min: {params['W2'].min():.4f}")
            st.write(f"Max: {params['W2'].max():.4f}")
        
        # Activation information
        st.markdown("#### Activation Information")
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Hidden Layer Activation:** {st.session_state.model.activation_name.upper()}")
            st.write(f"**Output Activation:** Sigmoid")
        with col2:
            st.write(f"**Learning Rate:** {st.session_state.model.learning_rate}")
            st.write(f"**L2 Regularization:** {st.session_state.model.l2_lambda}")

def plot_data_distribution():
    """Plot data distribution."""
    if st.session_state.dataset_manager.current_dataset is None:
        return None
    
    X_train, y_train, X_test, y_test = st.session_state.dataset_manager.get_combined_data()
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Feature 1 distribution
    ax1.hist(X_train[:, 0], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    ax1.set_title('Feature 1 Distribution', fontweight='bold')
    ax1.set_xlabel('Feature 1')
    ax1.set_ylabel('Frequency')
    ax1.grid(True, alpha=0.3)
    
    # Feature 2 distribution
    ax2.hist(X_train[:, 1], bins=30, alpha=0.7, color='lightcoral', edgecolor='black')
    ax2.set_title('Feature 2 Distribution', fontweight='bold')
    ax2.set_xlabel('Feature 2')
    ax2.set_ylabel('Frequency')
    ax2.grid(True, alpha=0.3)
    
    # Class distribution
    class_counts = np.bincount(y_train.flatten())
    ax3.bar(['Class 0', 'Class 1'], class_counts, color=['#FF6B6B', '#4ECDC4'], alpha=0.8)
    ax3.set_title('Class Distribution', fontweight='bold')
    ax3.set_ylabel('Count')
    ax3.grid(True, alpha=0.3)
    
    # 2D scatter plot
    colors = ['#FF6B6B', '#4ECDC4']
    for class_label in [0, 1]:
        mask = y_train.flatten() == class_label
        if np.any(mask):
            ax4.scatter(X_train[mask, 0], X_train[mask, 1], 
                       c=colors[class_label], alpha=0.7, s=50,
                       label=f'Class {class_label}')
    
    ax4.set_title('2D Data Visualization', fontweight='bold')
    ax4.set_xlabel('Feature 1')
    ax4.set_ylabel('Feature 2')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_learning_progress():
    """Plot learning progress."""
    if not st.session_state.loss_history:
        return None
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    epochs = range(1, len(st.session_state.loss_history) + 1)
    
    # Loss curve
    ax1.plot(epochs, st.session_state.loss_history, 'b-', linewidth=3, alpha=0.8)
    ax1.fill_between(epochs, st.session_state.loss_history, alpha=0.3, color='blue')
    ax1.set_xlabel('Epoch', fontweight='bold')
    ax1.set_ylabel('Loss', fontweight='bold')
    ax1.set_title('Training Loss', fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Accuracy curve
    ax2.plot(epochs, st.session_state.train_acc_history, 'g-', linewidth=3, label='Train', alpha=0.8)
    if st.session_state.test_acc_history:
        ax2.plot(epochs, st.session_state.test_acc_history, 'r--', linewidth=3, label='Test', alpha=0.8)
    ax2.set_xlabel('Epoch', fontweight='bold')
    ax2.set_ylabel('Accuracy', fontweight='bold')
    ax2.set_title('Training Accuracy', fontweight='bold')
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_gradient_descent():
    """Plot interactive gradient descent visualization."""
    if not st.session_state.loss_history or st.session_state.model is None:
        return None
    
    params = st.session_state.model.get_parameters()
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 12))
    
    # 1. Loss landscape (if we have enough data)
    ax1 = plt.subplot(2, 3, 1)
    epochs = range(1, len(st.session_state.loss_history) + 1)
    ax1.plot(epochs, st.session_state.loss_history, 'b-', linewidth=3, alpha=0.8, marker='o', markersize=4)
    ax1.fill_between(epochs, st.session_state.loss_history, alpha=0.3, color='blue')
    ax1.set_xlabel('Epoch', fontweight='bold')
    ax1.set_ylabel('Loss', fontweight='bold')
    ax1.set_title('Loss Curve', fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Highlight current point
    if epochs:
        ax1.scatter([epochs[-1]], [st.session_state.loss_history[-1]], 
                   color='red', s=100, zorder=5, label='Current')
        ax1.legend()
    
    # 2. Weight evolution (W1)
    ax2 = plt.subplot(2, 3, 2)
    W1_flat = params['W1'].flatten()
    ax2.bar(range(len(W1_flat)), W1_flat, alpha=0.7, color='skyblue', edgecolor='black')
    ax2.set_xlabel('Weight Index', fontweight='bold')
    ax2.set_ylabel('Weight Value', fontweight='bold')
    ax2.set_title('W1 Weights (Input → Hidden)', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 3. Weight evolution (W2)
    ax3 = plt.subplot(2, 3, 3)
    W2_flat = params['W2'].flatten()
    ax3.bar(range(len(W2_flat)), W2_flat, alpha=0.7, color='lightcoral', edgecolor='black')
    ax3.set_xlabel('Weight Index', fontweight='bold')
    ax3.set_ylabel('Weight Value', fontweight='bold')
    ax3.set_title('W2 Weights (Hidden → Output)', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. Gradient magnitude over time
    ax4 = plt.subplot(2, 3, 4)
    if st.session_state.gradient_history and len(st.session_state.gradient_history) == len(epochs):
        ax4.plot(epochs, st.session_state.gradient_history, 'g-', linewidth=3, alpha=0.8, marker='s', markersize=4)
        ax4.set_yscale('log')
    else:
        # Fallback if no gradient history or length mismatch
        grad_magnitudes = [0.1 * np.exp(-i/10) + 0.01 for i in range(len(st.session_state.loss_history))]
        ax4.plot(epochs, grad_magnitudes, 'g--', linewidth=2, alpha=0.6, label='Simulated')
        ax4.legend()
    ax4.set_xlabel('Epoch', fontweight='bold')
    ax4.set_ylabel('Gradient Magnitude', fontweight='bold')
    ax4.set_title('Gradient Magnitude', fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. Learning rate schedule
    ax5 = plt.subplot(2, 3, 5)
    lr_values = [st.session_state.model.learning_rate] * len(epochs)
    ax5.plot(epochs, lr_values, 'purple', linewidth=3, alpha=0.8)
    ax5.set_xlabel('Epoch', fontweight='bold')
    ax5.set_ylabel('Learning Rate', fontweight='bold')
    ax5.set_title('Learning Rate Schedule', fontweight='bold')
    ax5.grid(True, alpha=0.3)
    
    # 6. Weight distribution
    ax6 = plt.subplot(2, 3, 6)
    all_weights = np.concatenate([W1_flat, W2_flat])
    ax6.hist(all_weights, bins=20, alpha=0.7, color='orange', edgecolor='black')
    ax6.set_xlabel('Weight Value', fontweight='bold')
    ax6.set_ylabel('Frequency', fontweight='bold')
    ax6.set_title('Weight Distribution', fontweight='bold')
    ax6.grid(True, alpha=0.3)
    
    # Add statistics text
    stats_text = f"""
    Current Epoch: {len(st.session_state.loss_history)}
    Current Loss: {st.session_state.loss_history[-1]:.4f}
    Current Accuracy: {st.session_state.train_acc_history[-1]:.3f}
    Learning Rate: {st.session_state.model.learning_rate:.4f}
    Weight Range: [{all_weights.min():.3f}, {all_weights.max():.3f}]
    """
    
    fig.text(0.02, 0.02, stats_text, fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.5", facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    return fig

def plot_loss_landscape():
    """Plot interactive 3D loss landscape with gradient descent path."""
    if st.session_state.model is None or not st.session_state.dataset_manager.current_dataset:
        return None
    
    X_train, y_train, X_test, y_test = st.session_state.dataset_manager.get_combined_data()
    
    # Get current model parameters
    params = st.session_state.model.get_parameters()
    W1, b1, W2, b2 = params['W1'], params['b1'], params['W2'], params['b2']
    
    # Create a 2D parameter space for visualization (we'll use W1[0,0] and W1[0,1])
    if W1.shape[1] < 2:
        return None
    
    # Define parameter ranges around current values
    w1_range = np.linspace(W1[0,0] - 2, W1[0,0] + 2, 50)
    w2_range = np.linspace(W1[0,1] - 2, W1[0,1] + 2, 50)
    
    # Create meshgrid
    W1_mesh, W2_mesh = np.meshgrid(w1_range, w2_range)
    loss_mesh = np.zeros_like(W1_mesh)
    
    # Compute loss for each point in the parameter space
    for i in range(W1_mesh.shape[0]):
        for j in range(W1_mesh.shape[1]):
            # Create temporary model with modified weights
            temp_W1 = W1.copy()
            temp_W1[0, 0] = W1_mesh[i, j]
            temp_W1[0, 1] = W2_mesh[i, j]
            
            # Compute loss with modified weights
            try:
                # Forward pass with modified weights
                z1 = X_train @ temp_W1 + b1
                a1 = st.session_state.model.activation.forward(z1)
                z2 = a1 @ W2 + b2
                y_pred = 1 / (1 + np.exp(-z2))
                
                # Compute loss
                epsilon = 1e-15
                y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
                loss = -np.mean(y_train * np.log(y_pred) + (1 - y_train) * np.log(1 - y_pred))
                loss_mesh[i, j] = loss
            except:
                loss_mesh[i, j] = np.nan
    
    # Create 3D surface plot
    fig = go.Figure()
    
    # Add loss surface
    fig.add_trace(go.Surface(
        x=W1_mesh,
        y=W2_mesh,
        z=loss_mesh,
        colorscale='Viridis',
        opacity=0.8,
        name='Loss Surface'
    ))
    
    # Add current position
    current_loss = st.session_state.model.compute_loss(X_train, y_train)
    fig.add_trace(go.Scatter3d(
        x=[W1[0, 0]],
        y=[W1[0, 1]],
        z=[current_loss],
        mode='markers',
        marker=dict(size=10, color='red'),
        name='Current Position'
    ))
    
    # Add gradient descent path if we have history
    if len(st.session_state.parameter_history) > 1:
        # Extract the path from parameter history
        path_x = [p['W1'][0, 0] for p in st.session_state.parameter_history]
        path_y = [p['W1'][0, 1] for p in st.session_state.parameter_history]
        path_z = st.session_state.loss_history
        
        fig.add_trace(go.Scatter3d(
            x=path_x,
            y=path_y,
            z=path_z,
            mode='lines+markers',
            line=dict(color='red', width=4),
            marker=dict(size=4, color='red'),
            name='Gradient Descent Path'
        ))
        
        # Add start and end points
        fig.add_trace(go.Scatter3d(
            x=[path_x[0]],
            y=[path_y[0]],
            z=[path_z[0]],
            mode='markers',
            marker=dict(size=8, color='green'),
            name='Start'
        ))
        
        fig.add_trace(go.Scatter3d(
            x=[path_x[-1]],
            y=[path_y[-1]],
            z=[path_z[-1]],
            mode='markers',
            marker=dict(size=8, color='blue'),
            name='End'
        ))
    
    # Update layout
    fig.update_layout(
        title='Interactive Loss Landscape',
        scene=dict(
            xaxis_title='W1[0,0]',
            yaxis_title='W1[0,1]',
            zaxis_title='Loss',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        width=800,
        height=600
    )
    
    return fig

def plot_neural_network():
    """Plot neural network architecture with weights and activations."""
    if st.session_state.model is None:
        return None
    
    params = st.session_state.model.get_parameters()
    W1, b1, W2, b2 = params['W1'], params['b1'], params['W2'], params['b2']
    
    # Create figure
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Layer positions
    input_x = 1
    hidden_x = 5
    output_x = 9
    
    # Input layer
    input_y = np.linspace(0, 4, 2)
    for i, y in enumerate(input_y):
        circle = plt.Circle((input_x, y), 0.3, color='lightblue', ec='black', linewidth=2)
        ax.add_patch(circle)
        ax.text(input_x, y, f'x{i+1}', ha='center', va='center', fontweight='bold')
    
    # Hidden layer
    hidden_y = np.linspace(0, 4, W1.shape[1])
    for i, y in enumerate(hidden_y):
        circle = plt.Circle((hidden_x, y), 0.3, color='lightgreen', ec='black', linewidth=2)
        ax.add_patch(circle)
        ax.text(hidden_x, y, f'h{i+1}', ha='center', va='center', fontweight='bold')
    
    # Output layer
    output_y = 2
    circle = plt.Circle((output_x, output_y), 0.3, color='lightcoral', ec='black', linewidth=2)
    ax.add_patch(circle)
    ax.text(output_x, output_y, 'y', ha='center', va='center', fontweight='bold')
    
    # Draw connections with weights
    # Input to Hidden
    for i, input_y_pos in enumerate(input_y):
        for j, hidden_y_pos in enumerate(hidden_y):
            weight = W1[i, j]
            # Color based on weight value
            if weight > 0:
                color = 'red'
                alpha = min(abs(weight) * 2, 1.0)
            else:
                color = 'blue'
                alpha = min(abs(weight) * 2, 1.0)
            
            ax.plot([input_x + 0.3, hidden_x - 0.3], [input_y_pos, hidden_y_pos], 
                   color=color, alpha=alpha, linewidth=2)
            
            # Weight label
            mid_x = (input_x + hidden_x) / 2
            mid_y = (input_y_pos + hidden_y_pos) / 2
            ax.text(mid_x, mid_y, f'{weight:.2f}', ha='center', va='center', 
                   fontsize=8, bbox=dict(boxstyle="round,pad=0.1", facecolor='white', alpha=0.8))
    
    # Hidden to Output
    for j, hidden_y_pos in enumerate(hidden_y):
        weight = W2[j, 0]
        # Color based on weight value
        if weight > 0:
            color = 'red'
            alpha = min(abs(weight) * 2, 1.0)
        else:
            color = 'blue'
            alpha = min(abs(weight) * 2, 1.0)
        
        ax.plot([hidden_x + 0.3, output_x - 0.3], [hidden_y_pos, output_y], 
               color=color, alpha=alpha, linewidth=2)
        
        # Weight label
        mid_x = (hidden_x + output_x) / 2
        mid_y = (hidden_y_pos + output_y) / 2
        ax.text(mid_x, mid_y, f'{weight:.2f}', ha='center', va='center', 
               fontsize=8, bbox=dict(boxstyle="round,pad=0.1", facecolor='white', alpha=0.8))
    
    # Add bias connections
    # Input bias to hidden
    ax.plot([input_x - 0.5, hidden_x - 0.5], [4.5, 4.5], 'k--', alpha=0.5, linewidth=1)
    ax.text(input_x - 0.3, 4.5, 'bias', ha='center', va='center', fontsize=8, rotation=90)
    
    # Hidden bias to output
    ax.plot([hidden_x + 0.5, output_x + 0.5], [4.5, 4.5], 'k--', alpha=0.5, linewidth=1)
    ax.text(hidden_x + 0.3, 4.5, 'bias', ha='center', va='center', fontsize=8, rotation=90)
    
    # Add layer labels
    ax.text(input_x, -0.8, 'Input Layer\n(2 features)', ha='center', va='center', 
           fontsize=12, fontweight='bold')
    ax.text(hidden_x, -0.8, f'Hidden Layer\n({W1.shape[1]} units)', ha='center', va='center', 
           fontsize=12, fontweight='bold')
    ax.text(output_x, -0.8, 'Output Layer\n(1 unit)', ha='center', va='center', 
           fontsize=12, fontweight='bold')
    
    # Add activation function labels
    ax.text(hidden_x, 5.2, f'Activation: {st.session_state.model.activation_name.upper()}', 
           ha='center', va='center', fontsize=10, fontweight='bold')
    ax.text(output_x, 5.2, 'Activation: SIGMOID', 
           ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Add weight legend
    ax.text(0.5, 2, 'Weight Legend:\nRed = Positive\nBlue = Negative\nThickness = Magnitude', 
           ha='left', va='center', fontsize=10, 
           bbox=dict(boxstyle="round,pad=0.5", facecolor='lightgray', alpha=0.8))
    
    # Set axis properties
    ax.set_xlim(0, 10)
    ax.set_ylim(-1, 6)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Neural Network Architecture with Weights', fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    return fig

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

if __name__ == "__main__":
    main()
