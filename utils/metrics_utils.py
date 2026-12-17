"""
Metrics and Clinical Evaluation Utilities for Otoscopic Disease Recognition
===========================================================================
Calculates statistical and diagnostic metrics: Accuracy, Macro/Weighted F1,
Sensitivity (Recall), Specificity, Precision, ROC-AUC, Cohen's Kappa, and ECE.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    cohen_kappa_score,
    log_loss
)


def calculate_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """
    Computes Expected Calibration Error (ECE) for multi-class predictions.
    """
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]

        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return float(ece)


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str]
) -> Dict[str, Any]:
    """
    Calculates comprehensive diagnostic evaluation metrics.
    
    Args:
        y_true: Array of ground truth integer labels.
        y_prob: 2D array of class probability distributions (N x num_classes).
        class_names: List of disease class string names.
        
    Returns:
        Dictionary containing overall metrics and per-class breakdowns.
    """
    y_pred = np.argmax(y_prob, axis=1)
    n_classes = len(class_names)
    
    # Global metrics
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    
    # Top-2 accuracy
    top2_correct = 0
    top2_preds = np.argsort(y_prob, axis=1)[:, -2:]
    for i, true_lbl in enumerate(y_true):
        if true_lbl in top2_preds[i]:
            top2_correct += 1
    top2_acc = top2_correct / len(y_true)

    # Log loss
    try:
        loss = log_loss(y_true, y_prob)
    except Exception:
        loss = 0.0

    # Macro and weighted precision, recall, f1
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    # Multi-class ROC AUC
    try:
        macro_auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    except Exception:
        macro_auc = 0.0

    # ECE
    ece = calculate_ece(y_true, y_prob)

    # Per-class breakdown
    cm = confusion_matrix(y_true, y_pred)
    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    # Per-class specificity: TN / (TN + FP)
    per_class_metrics = {}
    for i, cls in enumerate(class_names):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - (tp + fn + fp)
        specificity = tn / (tn + fp + 1e-12)

        per_class_metrics[cls] = {
            "precision": float(per_p[i]),
            "recall": float(per_r[i]),
            "specificity": float(specificity),
            "f1-score": float(per_f1[i]),
            "support": int(per_support[i])
        }

    return {
        "Accuracy": float(acc),
        "Top2_Accuracy": float(top2_acc),
        "Balanced_Accuracy": float(bal_acc),
        "Macro_Precision": float(macro_p),
        "Macro_Recall": float(macro_r),
        "Macro_F1": float(macro_f1),
        "Weighted_F1": float(weighted_f1),
        "Cohen_Kappa": float(kappa),
        "Log_Loss": float(loss),
        "Macro_ROC_AUC": float(macro_auc),
        "ECE": float(ece),
        "Confusion_Matrix": cm,
        "Per_Class_Metrics": per_class_metrics
    }


def format_classification_report(metrics_dict: Dict[str, Any]) -> pd.DataFrame:
    """Formats per-class metrics dictionary into a clean pandas DataFrame."""
    per_class = metrics_dict["Per_Class_Metrics"]
    rows = []
    for cls, vals in per_class.items():
        rows.append({
            "Disease Class": cls,
            "Precision": f"{vals['precision']:.3f}",
            "Sensitivity (Recall)": f"{vals['recall']:.3f}",
            "Specificity": f"{vals['specificity']:.3f}",
            "F1-Score": f"{vals['f1-score']:.3f}",
            "Support": vals["support"]
        })
    df = pd.DataFrame(rows)
    return df
