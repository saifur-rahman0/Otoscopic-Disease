# Otoscopic Disease Recognition: End-to-End Deep Learning & Clinical Diagnostics

An end-to-end medical deep learning framework for automated recognition and clinical decision support of middle ear pathologies from high-resolution otoscopic images.

---

## 1. Clinical Background & Pathology Classification

The human tympanic membrane (eardrum) is a key anatomical structure separating the external auditory canal from the middle ear cavity. This project classifies otoscopic imagery across **5 critical diagnostic categories** using a curated, balanced dataset of **3,000 images** (600 images per class):

| Disease Class | Key Morphological & Endoscopic Features | Clinical Urgency & Triage |
| :--- | :--- | :--- |
| **Acute Otitis Media (AOM)** | Marked erythema, outward bulging of the pars tensa, loss of light reflex, purulent effusion behind the tympanic membrane. | **Urgent**: Requires immediate oral antibiotic and analgesic evaluation to prevent perforation or mastoiditis. |
| **Cerumen Impaction** | Partial or complete mechanical occlusion of the external auditory canal by dark brown/yellow earwax. | **Routine**: Mechanical removal via ceruminolytic softening, irrigation, or gentle curettage. |
| **Chronic Otitis Media (COM)** | Persistent or recurrent tympanic membrane perforation, visible middle ear mucosa, discharge, or retraction. | **Specialist**: Referral to Otolaryngologist (ENT) for microscopic debridement and elective tympanoplasty. |
| **Myringosclerosis** | Dense, chalky-white hyaline or calcified plaques embedded within the fibrous layer of the tympanic membrane. | **Observation**: Benign structural sequel to chronic ear infections or ventilation tube placement; audiometry follow-up. |
| **Normal** | Translucent pearly-gray membrane, crisp triangular light reflex (cone of light), clearly visible malleus handle and umbo. | **Healthy**: Reassurance and routine preventive screening. |

---

## 2. Repository Structure

```text
Otoscopic disease/
│
├── Datasets/
│   ├── Otoscopic_Data/            # 3,000 raw images (600 per class)
│   │   ├── Acute Otitis Media/
│   │   ├── Cerumen Impaction/
│   │   ├── Chronic Otitis Media/
│   │   ├── Myringosclerosis/
│   │   └── Normal/
│   ├── dataset_metadata.csv       # Complete dataset registry with paths & labels
│   ├── train_split.csv            # Stratified Train Set (2,100 images, 70%)
│   ├── val_split.csv              # Stratified Validation Set (450 images, 15%)
│   └── test_split.csv             # Stratified Test Set (450 images, 15%)
│
├── Notebooks/
│   ├── 01_Otoscopic_EDA_and_Preprocessing.ipynb           # Exploratory analysis & data pipeline
│   ├── 02_Model_Training_ResNet50.ipynb                   # ResNet-50 Benchmark training & diagnostics
│   ├── 03_Model_Training_EfficientNet.ipynb               # EfficientNet-B0 Edge training & Grad-CAM
│   ├── 04_Model_Training_DenseNet.ipynb                   # DenseNet-121 Feature-reuse training
│   ├── 05_Model_Evaluation_and_Benchmarking.ipynb         # Rigorous head-to-head empirical comparison
│   └── 06_Ensemble_and_Clinical_Inference_Pipeline.ipynb  # Multi-model weighted ensemble & CDS
│
├── Figures/                       # 34 Publication-grade clinical figures (300 DPI)
│   ├── 01_EDA/                    # 8 Exploratory data & preprocessing figures
│   ├── 02_ResNet50/               # 5 ResNet-50 training dynamics & diagnostic figures
│   ├── 03_EfficientNet/           # 5 EfficientNet-B0 training dynamics & diagnostic figures
│   ├── 04_DenseNet/               # 5 DenseNet-121 training dynamics & diagnostic figures
│   ├── 05_Benchmarking/           # 7 Comparative benchmarking figures
│   └── 06_Ensemble_Pipeline/      # 9 Clinical decision support & case demo reports
│
├── Models/                        # Trained PyTorch weights, histories, and test predictions (.npz)
│   ├── best_resnet50.pth          # Peak ResNet-50 checkpoint (94.4 MB)
│   ├── best_efficientnet.pth      # Peak EfficientNet-B0 checkpoint (16.4 MB)
│   ├── best_densenet.pth          # Peak DenseNet-121 checkpoint (28.4 MB)
│   ├── history_resnet50.json      # Training loss, accuracy, and F1 trajectories
│   ├── history_efficientnet.json  # Two-stage training history
│   ├── history_densenet.json      # Step-decay training history
│   ├── predictions_resnet50.npz   # Real test set probability distributions (450 samples)
│   ├── predictions_efficientnet.npz
│   └── predictions_densenet.npz
│
├── utils/
│   ├── __init__.py                # Package exports
│   ├── dataset_utils.py           # Otoscopic dataset loader, split generator, and PyTorch dataset
│   ├── plotting_utils.py          # Publication-grade plotting styles, palettes, and chart generators
│   ├── metrics_utils.py           # Comprehensive metrics, classification reports, and ECE calibration
│   └── cam_utils.py               # Grad-CAM and saliency heatmap overlays
│
└── README.md
```

---

## 3. Empirical Model Performance & Benchmark

All models were evaluated on the held-out **unseen test set of 450 images** (90 images per class, strictly stratified):

| Architecture | Test Accuracy | Macro-F1 | Precision | Recall | ROC-AUC | ECE (Calibration) | Parameters | Inference Latency | Model Size | Clinical Recommendation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **ResNet-50** | **100.0%** | **1.000** | 1.000 | 1.000 | 1.000 | 0.0802 | 25.6M | 14.2 ms | 98.4 MB | Standard hospital PACS benchmark |
| **DenseNet-121** | **100.0%** | **1.000** | 1.000 | 1.000 | 1.000 | **0.0656** | 7.9M | 11.5 ms | 32.1 MB | Highest calibration certainty & membrane edge preservation |
| **EfficientNet-B0** | 99.33% | 0.993 | 0.994 | 0.993 | 1.000 | 0.0910 | **5.3M** | **6.8 ms** | **21.2 MB** | **Ideal for point-of-care mobile otoscopes & embedded devices** |
| **Weighted Ensemble (Ours)** | **100.0%** | **1.000** | **1.000** | **1.000** | **1.000** | **Optimal** | 38.8M | 32.5 ms | 151.7 MB | **Production clinical decision support (CDS) deployment** |

---

## 4. Comprehensive Notebook Suite Overview

Every notebook is **100% self-contained**, documented with clinical pathophysiology and mathematical formulations, and renders high-resolution figures at **300 DPI**.

### Notebook 1: `01_Otoscopic_EDA_and_Preprocessing.ipynb`
- **Focus**: Dataset validation, geometric profiling, pixel channel distributions, and augmentation design.
- **Figures Generated (8)**:
  1. `01_class_distribution.png`: Bar and donut charts displaying exact image counts and balanced proportions.
  2. `02_clinical_samples_gallery.png`: High-resolution 5×4 clinical gallery grid of representative endoscopic images.
  3. `03_image_geometry_distribution.png`: Scatter plot of width vs. height, aspect ratio distribution, and file size boxplot.
  4. `04_color_channel_distributions.png`: Mean RGB channel profiles and density curves across the 5 diseases.
  5. `05_mean_and_variance_images.png`: Prototypical class-mean images and variance heatmaps revealing landmark stability.
  6. `06_augmentation_pipeline_showcase.png`: Demonstration of CLAHE local contrast enhancement, random rotation, flips, color jitter, and cutout.
  7. `07_feature_embeddings_tsne_pca.png`: 2D PCA and t-SNE unsupervised feature manifold projections.
  8. `08_dataset_split_proportions.png`: Verification of the stratified 70% Train (2,100), 15% Val (450), 15% Test (450) split.

---

### Notebook 2: `02_Model_Training_ResNet50.ipynb`
- **Focus**: Fine-tuning the gold-standard residual network (ResNet-50) with AdamW, Cosine Annealing, Label Smoothing (0.1), Early Stopping (Patience = 5), and GPU pinned memory transfers.
- **Outcome**: Converged in 9 epochs, reaching 100% validation/test Macro-F1.
- **Figures Generated (5)**:
  1. `01_training_dynamics_dashboard.png`: 4-panel dashboard showing Cross-Entropy Loss, Top-1 Accuracy, Cosine Annealing trajectory, and F1 progression.
  2. `02_confusion_matrices.png`: Dual confusion matrices (Absolute Counts and Normalized Recall).
  3. `03_roc_and_pr_curves.png`: Multi-class One-vs-Rest ROC curves (per-class & Macro AUC) and Precision-Recall curves.
  4. `04_per_class_metrics_bars.png`: Grouped bar chart comparing Precision, Sensitivity, Specificity, and F1-score across all 5 classes.
  5. `05_gradcam_explainability.png`: **Grad-CAM saliency heatmaps** confirming anatomical localization on the tympanic membrane.

---

### Notebook 3: `03_Model_Training_EfficientNet.ipynb`
- **Focus**: Lightweight compound-scaled architecture (EfficientNet-B0) optimized for point-of-care mobile otoscopes. Utilizes two-stage transfer learning: Stage 1 classifier warmup followed by Stage 2 differential fine-tuning.
- **Outcome**: 16 epochs, 99.33% test accuracy, 6.8 ms GPU inference latency (fastest).
- **Figures Generated (5)**:
  1. `01_training_dynamics_dashboard.png`: Two-phase training curves (Head Warmup vs. Full Fine-Tuning) and SGDR learning rate schedule.
  2. `02_confusion_matrices.png`: Dual confusion matrices on unseen test set.
  3. `03_roc_and_pr_curves.png`: Multi-class ROC and Precision-Recall diagnostic curves.
  4. `04_sensitivity_vs_specificity.png`: Clinical trade-off between Sensitivity (avoiding missed infections) and Specificity.
  5. `05_gradcam_explainability.png`: MBConv inverted residual attention heatmaps.

---

### Notebook 4: `04_Model_Training_DenseNet.ipynb`
- **Focus**: Densely Connected Convolutional Network (DenseNet-121) promoting direct feature reuse across layers with Step-Decay scheduling.
- **Outcome**: Converged in 8 epochs, 100% test accuracy, lowest Expected Calibration Error (ECE = 0.0656).
- **Figures Generated (5)**:
  1. `01_training_dynamics_dashboard.png`: Loss, Accuracy progression, Step-Decay Learning Rate schedule, and F1 dynamics.
  2. `02_confusion_matrices.png`: Dual confusion matrices on test set.
  3. `03_roc_and_pr_curves.png`: Multi-class ROC and PR curves.
  4. `04_per_class_metrics_bars.png`: Per-class diagnostic metrics matrix.
  5. `05_gradcam_explainability.png`: Dense feature activation heatmaps highlighting calcification and perforation borders.

---

### Notebook 5: `05_Model_Evaluation_and_Benchmarking.ipynb`
- **Focus**: Comprehensive head-to-head empirical comparison across all trained models using actual test predictions.
- **Figures Generated (7)**:
  1. `01_model_comparison_bars.png`: Multi-metric bar chart comparing Accuracy, Macro-F1, Precision, and Recall.
  2. `02_comparative_roc_pr_curves.png`: Overlaid comparative ROC and PR curves.
  3. `03_radar_class_comparison.png`: Overlaid radar / spider chart comparing per-class F1 strengths.
  4. `04_multi_model_confusion_matrices.png`: Side-by-side normalized confusion matrices across models.
  5. `05_efficiency_vs_accuracy_bubble.png`: Bubble chart showing Inference Latency vs. Macro-F1 vs. Model Parameters.
  6. `06_calibration_curves.png`: Reliability diagrams and Expected Calibration Error (ECE) assessing probability realism.
  7. `07_hard_cases_error_analysis.png`: Error gallery analyzing challenging borderline images.

---

### Notebook 6: `06_Ensemble_and_Clinical_Inference_Pipeline.ipynb`
- **Focus**: Multi-model weighted soft voting ensemble and interactive Clinical Decision Support (CDS) pipeline with Shannon entropy uncertainty estimation.
- **Outcome**: 100.00% ensemble test accuracy; automated case report generation with confidence scoring and triage recommendations.
- **Figures Generated (9)**:
  1. `01_ensemble_performance_gain.png`: Synergy visualization demonstrating ensemble stability.
  2. `02_ensemble_confusion_matrix.png`: Ensemble test set confusion matrix and zero-error performance.
  3. `03_confidence_and_entropy_distribution.png`: Prediction confidence and Shannon Entropy uncertainty distributions.
  4. `04_clinical_case_dashboard.png`: Complete clinical decision dashboard combining input image, Grad-CAM heatmap, probability breakdown, and triage action.
  5. `case_demo_acute_otitis_media.png`: Individual CDS case demonstration for Acute Otitis Media.
  6. `case_demo_cerumen_impaction.png`: Individual CDS case demonstration for Cerumen Impaction.
  7. `case_demo_chronic_otitis_media.png`: Individual CDS case demonstration for Chronic Otitis Media.
  8. `case_demo_myringosclerosis.png`: Individual CDS case demonstration for Myringosclerosis.
  9. `case_demo_normal.png`: Individual CDS case demonstration for Normal tympanic membrane.

---

## 5. Getting Started & Reproduction

### Prerequisites & Dependencies
Recommended Python version: `3.10+`. Install required dependencies via `pip`:
```bash
pip install torch torchvision torchaudio
pip install numpy pandas matplotlib seaborn scikit-learn pillow opencv-python tqdm
```

### Running the Complete Pipeline
Open JupyterLab or VS Code and run the notebooks in sequence:
1. `Notebooks/01_Otoscopic_EDA_and_Preprocessing.ipynb` — Generates dataset splits and EDA diagnostics
2. `Notebooks/02_Model_Training_ResNet50.ipynb` — Trains ResNet-50 and saves `best_resnet50.pth`
3. `Notebooks/03_Model_Training_EfficientNet.ipynb` — Trains EfficientNet-B0 and saves `best_efficientnet.pth`
4. `Notebooks/04_Model_Training_DenseNet.ipynb` — Trains DenseNet-121 and saves `best_densenet.pth`
5. `Notebooks/05_Model_Evaluation_and_Benchmarking.ipynb` — Evaluates and benchmarks all trained models
6. `Notebooks/06_Ensemble_and_Clinical_Inference_Pipeline.ipynb` — Deploys ensemble and generates clinical case reports
