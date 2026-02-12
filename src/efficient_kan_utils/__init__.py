"""efficient-kan-enhanced: Analysis, visualization, and training utilities for KAN."""
from .analysis import model_summary, layer_summary, count_parameters, spline_statistics
from .visualization import plot_activations, ascii_activations, plot_network, format_summary_table
from .trainer import KANTrainer, TrainingConfig

__version__ = "1.0.0"
