"""
Publication-Quality Plotting Utilities for Otoscopic Disease Recognition
========================================================================
Generates clean, aesthetic medical diagnostic figures (300 DPI) for EDA,
training dynamics, evaluation metrics, and comparative benchmarking.
"""

import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Color palette tailored for the 5 otoscopic classes
DISEASE_COLORS = {
    "Acute Otitis Media": "#E63946",       # Vibrant Crimson / Inflammatory Red
    "Cerumen Impaction": "#E76F51",        # Amber / Ochre
    "Chronic Otitis Media": "#F4A261",     # Warm Ochre / Coral
    "Myringosclerosis": "#2A9D8F",         # Sea Teal / Plaque
    "Normal": "#264653"                    # Deep Marine / Healthy Navy
}

MODEL_PALETTE = ["#264653", "#2A9D8F", "#E76F51", "#E63946", "#9B5DE5", "#00B4D8"]


def set_medical_plot_style():
    """Configures matplotlib and seaborn for publication-grade medical figures."""
    sns.set_theme(style="whitegrid", font="sans-serif")
    plt.rcParams.update({
        "figure.titlesize": 16,
        "figure.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.titleweight": "semibold",
        "axes.labelsize": 11,
        "axes.labelweight": "medium",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "legend.title_fontsize": 11,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--"
    })


def save_or_show(fig: plt.Figure, save_path: Optional[str] = None):
    """Saves figure to disk if save_path is provided, and renders it."""
    fig.tight_layout()      # arrange before saving, otherwise labels overlap in the saved file
    if save_path:
        out_dir = Path(save_path).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"[Figure Saved] -> {save_path}")
    plt.show()
    plt.close(fig)


def plot_class_distribution(
    class_counts: Dict[str, int],
    title: str = "Otoscopic Disease Dataset - Class Distribution & Proportions",
    save_path: Optional[str] = None
):
    """Plots a combined Bar Chart and Donut Chart of class distribution."""
    set_medical_plot_style()
    classes = list(class_counts.keys())
    counts = list(class_counts.values())
    total = sum(counts)
    colors = [DISEASE_COLORS.get(c, "#457B9D") for c in classes]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.2, 1]})

    # Bar Chart
    bars = axes[0].bar(classes, counts, color=colors, edgecolor="black", linewidth=1.2, alpha=0.9)
    axes[0].set_title("Sample Count per Disease Category", pad=12)
    axes[0].set_ylabel("Number of Images")
    axes[0].set_xticklabels(classes, rotation=25, ha="right")
    axes[0].set_ylim(0, max(counts) * 1.18)

    for bar, count in zip(bars, counts):
        pct = (count / total) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (max(counts) * 0.02),
            f"{count:,}\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold"
        )

    # Donut Chart
    wedges, texts, autotexts = axes[1].pie(
        counts,
        labels=classes,
        colors=colors,
        autopct="%1.1f%%",
        startangle=140,
        pctdistance=0.75,
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2)
    )
    plt.setp(autotexts, size=9.5, weight="bold", color="white")
    axes[1].set_title(f"Class Proportions (Total: {total:,} images)", pad=12)

    fig.suptitle(title, y=1.02)
    save_or_show(fig, save_path)


def plot_training_curves(
    history: Dict[str, List[float]],
    model_name: str = "Model",
    save_path: Optional[str] = None
):
    """
    Plots a 4-panel training dynamics dashboard:
    1. Loss Curves (Train vs Validation with minimum validation loss highlight)
    2. Accuracy Curves (Train vs Validation with peak accuracy highlight)
    3. Learning Rate Progression
    4. Validation F1-Score Curves (Macro vs Weighted)
    """
    set_medical_plot_style()
    epochs = range(1, len(history["train_loss"]) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    
    # 1. Loss Curve
    axes[0, 0].plot(epochs, history["train_loss"], label="Train Loss", color="#1D3557", lw=2.2)
    axes[0, 0].plot(epochs, history["val_loss"], label="Val Loss", color="#E63946", lw=2.2, ls="--")
    min_val_loss = min(history["val_loss"])
    min_epoch = history["val_loss"].index(min_val_loss) + 1
    axes[0, 0].scatter([min_epoch], [min_val_loss], color="#E63946", s=90, zorder=5)
    axes[0, 0].annotate(
        f"Min Val Loss: {min_val_loss:.4f} (Ep {min_epoch})",
        xy=(min_epoch, min_val_loss),
        xytext=(min_epoch, min_val_loss + 0.15 * (max(history["val_loss"]) - min_val_loss + 1e-5)),
        arrowprops=dict(facecolor="#E63946", arrowstyle="->", lw=1.5),
        fontweight="bold", fontsize=9.5
    )
    axes[0, 0].set_title("Cross-Entropy Loss Progression")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend(loc="upper right")

    # 2. Accuracy Curve
    axes[0, 1].plot(epochs, history["train_acc"], label="Train Accuracy", color="#2A9D8F", lw=2.2)
    axes[0, 1].plot(epochs, history["val_acc"], label="Val Accuracy", color="#F4A261", lw=2.2, ls="--")
    max_val_acc = max(history["val_acc"])
    max_epoch = history["val_acc"].index(max_val_acc) + 1
    axes[0, 1].scatter([max_epoch], [max_val_acc], color="#F4A261", s=90, zorder=5)
    axes[0, 1].annotate(
        f"Peak Val Acc: {max_val_acc*100:.2f}% (Ep {max_epoch})",
        xy=(max_epoch, max_val_acc),
        xytext=(max_epoch, max_val_acc - 0.12 * (max_val_acc - min(history["val_acc"]) + 1e-5)),
        arrowprops=dict(facecolor="#F4A261", arrowstyle="->", lw=1.5),
        fontweight="bold", fontsize=9.5
    )
    axes[0, 1].set_title("Classification Accuracy Progression")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].legend(loc="lower right")

    # 3. Learning Rate
    lr_key = "lr" if "lr" in history else "learning_rate"
    lrs = history.get(lr_key, [1e-4] * len(epochs))
    axes[1, 0].plot(epochs, lrs, color="#6A0572", lw=2.2)
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_title("Learning Rate Schedule (Cosine / Step Decay)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Learning Rate (Log Scale)")

    # 4. F1-Score Progression
    macro_f1 = history.get("val_macro_f1", history.get("val_f1", history["val_acc"]))
    weighted_f1 = history.get("val_weighted_f1", history.get("val_acc"))
    axes[1, 1].plot(epochs, macro_f1, label="Val Macro F1", color="#3A86FF", lw=2.2)
    axes[1, 1].plot(epochs, weighted_f1, label="Val Weighted F1", color="#FF006E", lw=2.2, ls=":")
    axes[1, 1].set_title("Validation F1-Score Dynamics")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("F1 Score")
    axes[1, 1].legend(loc="lower right")

    fig.suptitle(f"{model_name} - Comprehensive Training & Validation Dynamics", y=1.01)
    save_or_show(fig, save_path)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    model_name: str = "Model",
    save_path: Optional[str] = None
):
    """Plots side-by-side Raw Counts and Normalized Confusion Matrix heatmaps."""
    set_medical_plot_style()
    cm_norm = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-12)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Raw counts
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=True,
        xticklabels=class_names, yticklabels=class_names, ax=axes[0],
        linewidths=1, linecolor="white"
    )
    axes[0].set_title("Confusion Matrix (Absolute Counts)")
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("Ground Truth Class")
    axes[0].tick_params(axis="x", rotation=25)

    # Normalized percentages
    sns.heatmap(
        cm_norm, annot=True, fmt=".1%", cmap="YlGnBu", cbar=True,
        xticklabels=class_names, yticklabels=class_names, ax=axes[1],
        linewidths=1, linecolor="white"
    )
    axes[1].set_title("Normalized Confusion Matrix (Recall / Sensitivity)")
    axes[1].set_xlabel("Predicted Class")
    axes[1].set_ylabel("Ground Truth Class")
    axes[1].tick_params(axis="x", rotation=25)

    fig.suptitle(f"{model_name} - Diagnostic Confusion Matrices", y=1.02)
    save_or_show(fig, save_path)


def plot_multiclass_roc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    model_name: str = "Model",
    save_path: Optional[str] = None
):
    """Plots One-vs-Rest ROC curves per class with individual and Macro AUCs."""
    from sklearn.metrics import roc_curve, auc
    set_medical_plot_style()
    
    n_classes = len(class_names)
    # Binarize if categorical
    if y_true.ndim == 1:
        from sklearn.preprocessing import label_binarize
        y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
    else:
        y_true_bin = y_true

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    
    # Individual classes
    all_fpr = np.linspace(0, 1, 100)
    mean_tpr = 0.0

    for i, cls in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        color = DISEASE_COLORS.get(cls, MODEL_PALETTE[i % len(MODEL_PALETTE)])
        ax.plot(fpr, tpr, color=color, lw=2.2, label=f"{cls} (AUC = {roc_auc:.3f})")
        mean_tpr += np.interp(all_fpr, fpr, tpr)

    # Macro-average
    mean_tpr /= n_classes
    macro_auc = auc(all_fpr, mean_tpr)
    ax.plot(all_fpr, mean_tpr, color="#000000", lw=2.8, ls="--", label=f"Macro-Average (AUC = {macro_auc:.3f})")

    # Chance baseline
    ax.plot([0, 1], [0, 1], color="gray", lw=1.5, ls=":", label="Chance Baseline (AUC = 0.500)")

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax.set_title(f"{model_name} - Multi-Class ROC Curves", pad=12)
    ax.legend(loc="lower right", framealpha=0.95)

    save_or_show(fig, save_path)


def plot_multiclass_pr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    model_name: str = "Model",
    save_path: Optional[str] = None
):
    """Plots Precision-Recall curves per class with Average Precision (AP) scores."""
    from sklearn.metrics import precision_recall_curve, average_precision_score
    set_medical_plot_style()
    
    n_classes = len(class_names)
    if y_true.ndim == 1:
        from sklearn.preprocessing import label_binarize
        y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
    else:
        y_true_bin = y_true

    fig, ax = plt.subplots(figsize=(8.5, 7.5))

    for i, cls in enumerate(class_names):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_prob[:, i])
        ap = average_precision_score(y_true_bin[:, i], y_prob[:, i])
        color = DISEASE_COLORS.get(cls, MODEL_PALETTE[i % len(MODEL_PALETTE)])
        ax.plot(recall, precision, color=color, lw=2.2, label=f"{cls} (AP = {ap:.3f})")

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (Positive Predictive Value)")
    ax.set_title(f"{model_name} - Multi-Class Precision-Recall Curves", pad=12)
    ax.legend(loc="lower left", framealpha=0.95)

    save_or_show(fig, save_path)


def plot_per_class_metrics(
    report_dict: Dict[str, Dict[str, float]],
    class_names: List[str],
    model_name: str = "Model",
    save_path: Optional[str] = None
):
    """Grouped bar chart for Precision, Recall, and F1-score across disease classes."""
    set_medical_plot_style()
    
    precisions = [report_dict[cls]["precision"] for cls in class_names]
    recalls = [report_dict[cls]["recall"] for cls in class_names]
    f1s = [report_dict[cls]["f1-score"] for cls in class_names]

    x = np.arange(len(class_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 6))
    r1 = ax.bar(x - width, precisions, width, label="Precision", color="#3A86FF", edgecolor="black", lw=1)
    r2 = ax.bar(x, recalls, width, label="Recall", color="#FF006E", edgecolor="black", lw=1)
    r3 = ax.bar(x + width, f1s, width, label="F1-Score", color="#8338EC", edgecolor="black", lw=1)

    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_title(f"{model_name} - Diagnostic Metrics by Disease Class")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=20, ha="right")
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right")

    for rects in [r1, r2, r3]:
        for rect in rects:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2, h + 0.02,
                f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold"
            )

    save_or_show(fig, save_path)


def plot_radar_comparison(
    models_metrics: Dict[str, List[float]],
    categories: List[str],
    title: str = "Multi-Model Disease Classification Strengths (F1 Radar)",
    save_path: Optional[str] = None
):
    """Plots a radar / spider chart comparing models across classes."""
    set_medical_plot_style()
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    plt.xticks(angles[:-1], categories, fontsize=10, fontweight="bold")
    ax.set_rscale("linear")
    ax.set_ylim(0.5, 1.0)
    plt.yticks([0.6, 0.7, 0.8, 0.9, 1.0], ["0.6", "0.7", "0.8", "0.9", "1.0"], color="grey", size=8)

    for i, (m_name, values) in enumerate(models_metrics.items()):
        vals = values + values[:1]
        color = MODEL_PALETTE[i % len(MODEL_PALETTE)]
        ax.plot(angles, vals, linewidth=2, linestyle="solid", label=m_name, color=color)
        ax.fill(angles, vals, color=color, alpha=0.15)

    plt.title(title, size=14, y=1.08, fontweight="bold")
    plt.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
    save_or_show(fig, save_path)


def plot_model_comparison_bars(
    metrics_df,
    title: str = "Comprehensive Model Benchmark Comparison",
    save_path: Optional[str] = None
):
    """
    Plots a grouped bar chart comparing multiple models on:
    Accuracy, Macro-F1, Precision, and Recall.
    """
    set_medical_plot_style()
    models = metrics_df["Model"].tolist()
    metrics = ["Accuracy", "Macro-F1", "Precision", "Recall"]

    x = np.arange(len(models))
    width = 0.2
    colors = ["#1D3557", "#457B9D", "#A8DADC", "#E63946"]

    fig, ax = plt.subplots(figsize=(12, 6.5))
    for i, metric in enumerate(metrics):
        vals = metrics_df[metric].tolist()
        rects = ax.bar(x + (i - 1.5) * width, vals, width, label=metric, color=colors[i], edgecolor="black", lw=1)
        for rect in rects:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2, h + 0.015,
                f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold", rotation=45
            )

    ax.set_title(title, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight="bold")
    ax.set_ylabel("Metric Score (0.0 - 1.0)")
    ax.set_ylim(0.5, 1.15)
    ax.legend(loc="upper right")

    save_or_show(fig, save_path)


def plot_calibration_curve(
    y_true: np.ndarray,
    models_probs: Dict[str, np.ndarray],
    save_path: Optional[str] = None
):
    """Plots reliability diagrams (calibration curves) for multiple models."""
    from sklearn.calibration import calibration_curve
    set_medical_plot_style()
    
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.plot([0, 1], [0, 1], "k:", label="Perfectly Calibrated", lw=1.8)

    for i, (m_name, probs) in enumerate(models_probs.items()):
        # Max confidence calibration
        confidences = np.max(probs, axis=1)
        preds = np.argmax(probs, axis=1)
        accuracies = (preds == y_true).astype(int)
        
        fraction_of_positives, mean_predicted_value = calibration_curve(accuracies, confidences, n_bins=10)
        color = MODEL_PALETTE[i % len(MODEL_PALETTE)]
        ax.plot(mean_predicted_value, fraction_of_positives, "s-", color=color, lw=2.2, label=m_name)

    ax.set_ylabel("Fraction of Correct Diagnoses (Empirical Accuracy)")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylim([-0.05, 1.05])
    ax.set_title("Reliability Diagram / Calibration Curves (ECE Assessment)", pad=12)
    ax.legend(loc="lower right")

    save_or_show(fig, save_path)
