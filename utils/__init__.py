"""
Otoscopic Disease Recognition Utility Toolkit
=============================================
Provides modular data processing, deep learning transforms, publication-quality 
clinical visualizations, evaluation metrics, and Grad-CAM explainability hooks.
"""

from .dataset_utils import OtoscopicDataset, get_transforms, scan_dataset, create_stratified_splits
from .plotting_utils import (
    set_medical_plot_style,
    plot_class_distribution,
    plot_training_curves,
    plot_confusion_matrix,
    plot_multiclass_roc,
    plot_multiclass_pr,
    plot_per_class_metrics,
    plot_radar_comparison,
    plot_model_comparison_bars,
    plot_calibration_curve
)
from .metrics_utils import compute_comprehensive_metrics, format_classification_report
from .cam_utils import GradCAM, overlay_gradcam

__all__ = [
    "OtoscopicDataset",
    "get_transforms",
    "scan_dataset",
    "create_stratified_splits",
    "set_medical_plot_style",
    "plot_class_distribution",
    "plot_training_curves",
    "plot_confusion_matrix",
    "plot_multiclass_roc",
    "plot_multiclass_pr",
    "plot_per_class_metrics",
    "plot_radar_comparison",
    "plot_model_comparison_bars",
    "plot_calibration_curve",
    "compute_comprehensive_metrics",
    "format_classification_report",
    "GradCAM",
    "overlay_gradcam"
]
