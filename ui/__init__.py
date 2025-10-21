"""
UI modules for the DL Playground.
"""

from .controls import (
    render_dataset_controls, render_model_controls, render_training_controls,
    render_visualization_controls, render_gradient_check_controls,
    render_status_badges, render_dataset_info, render_model_info,
    render_training_info, clear_session_state_flags
)
from .plots import (
    plot_decision_boundary, plot_loss_curve, plot_accuracy_curve,
    plot_weight_heatmap, plot_gradient_norms, plot_gradient_field,
    plot_activation_landscape, plot_parameter_evolution, plot_training_summary
)
from .math_explain import (
    render_complete_math_explanation, render_gradient_check_results,
    render_parameter_info, render_training_info as render_math_training_info
)

__all__ = [
    "render_dataset_controls", "render_model_controls", "render_training_controls",
    "render_visualization_controls", "render_gradient_check_controls",
    "render_status_badges", "render_dataset_info", "render_model_info",
    "render_training_info", "clear_session_state_flags",
    "plot_decision_boundary", "plot_loss_curve", "plot_accuracy_curve",
    "plot_weight_heatmap", "plot_gradient_norms", "plot_gradient_field",
    "plot_activation_landscape", "plot_parameter_evolution", "plot_training_summary",
    "render_complete_math_explanation", "render_gradient_check_results",
    "render_parameter_info", "render_math_training_info"
]
