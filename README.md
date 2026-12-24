# Otoscopic Disease Recognition: End-to-End Deep Learning & Clinical Diagnostics

An end-to-end medical deep learning framework for automated recognition and clinical decision support of middle ear pathologies from high-resolution otoscopic images.

---

## 1. Clinical Background & Pathology Classification

The human tympanic membrane (eardrum) is a key anatomical structure separating the external auditory canal from the middle ear cavity. This project classifies otoscopic imagery across **5 critical diagnostic categories** using a balanced dataset of **3,000 images** (600 per class). The files are rotated and mirrored copies of **484 distinct photographs**:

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
├── backend/                       # FastAPI service of the EarCare application (uses Models/)
├── Retraining/                    # Leak-free split, retraining, evaluation and error analysis
├── Datasets/
│   ├── Otoscopic_Data/            # 3,000 raw images (600 per class)
│   │   ├── Acute Otitis Media/
│   │   ├── Cerumen Impaction/
│   │   ├── Chronic Otitis Media/
│   │   ├── Myringosclerosis/
│   │   └── Normal/
│   ├── dataset_metadata.csv       # Complete dataset registry with paths & labels
│   ├── train_split.csv            # Leak-free training set (2,112 files, 340 photographs)
│   ├── val_split.csv              # Leak-free validation set (444 files, 72 photographs)
│   ├── test_split.csv             # Leak-free test set (444 files, 72 photographs)
│   └── Original_Split/            # First random split, kept for comparison
│
├── Notebooks/
│   ├── 01_Otoscopic_EDA_and_Preprocessing.ipynb           # Exploratory analysis & data pipeline
│   ├── 02_Model_Training_ResNet50.ipynb                   # ResNet-50 Benchmark training & diagnostics
│   ├── 03_Model_Training_EfficientNet.ipynb               # EfficientNet-B0 Edge training & Grad-CAM
│   ├── 04_Model_Training_DenseNet.ipynb                   # DenseNet-121 Feature-reuse training
│   ├── 05_Model_Evaluation_and_Benchmarking.ipynb         # Rigorous head-to-head empirical comparison
│   └── 06_Ensemble_and_Clinical_Inference_Pipeline.ipynb  # Multi-model weighted ensemble & CDS
│
├── Figures/                       # All figures (300 DPI)
│   ├── 01_EDA/                    # 8 Exploratory data & preprocessing figures
│   ├── 02_ResNet50/               # 5 ResNet-50 training dynamics & diagnostic figures
│   ├── 03_EfficientNet/           # 5 EfficientNet-B0 training dynamics & diagnostic figures
│   ├── 04_DenseNet/               # 5 DenseNet-121 training dynamics & diagnostic figures
│   ├── 05_Benchmarking/           # 7 Comparative benchmarking figures
│   ├── 06_Ensemble_Pipeline/      # 9 Clinical decision support & case demo reports
│   ├── 07_Project_Book/           # Every figure of the project book
│   └── Original_Split/            # Figures of the first training, kept for comparison
│
├── Models/                        # Trained PyTorch weights, histories, and test predictions (.npz)
│   ├── best_resnet50.pth          # Retrained ResNet-50 checkpoint (94.4 MB)
│   ├── best_efficientnet.pth      # Retrained EfficientNet-B0 checkpoint (16.4 MB)
│   ├── best_densenet.pth          # Retrained DenseNet-121 checkpoint (28.4 MB)
│   ├── history_resnet50.json      # Training loss, accuracy, and F1 trajectories
│   ├── history_efficientnet.json  # Two-stage training history
│   ├── history_densenet.json      # Step-decay training history
│   ├── predictions_resnet50.npz   # Real test set probability distributions (444 samples)
│   ├── predictions_efficientnet.npz
│   ├── predictions_densenet.npz
│   └── Original_Split/            # Models of the first training, kept for comparison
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

## 3. Model Performance

### Why the results changed
The first evaluation reported 99.3% to 100% accuracy. An audit showed that this was not valid: every test image had a rotated or mirrored copy in the training set. All copies of a photograph now stay in one subset, and the three networks were trained again on this leak-free split.

### Results on the leak-free test set (444 files from 72 photographs)

| Model | Accuracy (95% interval) | Macro-F1 | ROC-AUC | ECE | Accuracy on the original split |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0** | **90.5%** (82.9–96.7) | **0.894** | 0.982 | 0.057 | 99.3% (not valid) |
| **Weighted ensemble** | 88.5% (79.0–97.0) | 0.877 | 0.982 | **0.049** | 100% (not valid) |
| **DenseNet-121** | 86.9% (76.7–96.1) | 0.866 | 0.977 | 0.055 | 100% (not valid) |
| **ResNet-50** | 83.6% (71.2–94.7) | 0.830 | 0.975 | 0.110 | 100% (not valid) |

The ensemble and EfficientNet-B0 cannot be told apart with this small test set.

### Known limits
- The ensemble reports 43% of the normal test images as diseased.
- Acute Otitis Media looks perfect (100% recall), but its images come from another source. A classifier that sees only the image corners also finds this class, so the result is not reliable.
- There is no test on images from another hospital. **The system is a prototype and not a medical device.**

---

## 4. Comprehensive Notebook Suite Overview

Every notebook is documented with clinical background and formulas, uses the leak-free split and the retrained models, and renders high-resolution figures at **300 DPI**.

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
  8. `08_dataset_split_proportions.png`: The leak-free split (2,112 / 444 / 444 files).

---

### Notebook 2: `02_Model_Training_ResNet50.ipynb`
- **Focus**: Fine-tuning the gold-standard residual network (ResNet-50) with AdamW, Cosine Annealing, Label Smoothing (0.1), Early Stopping (Patience = 5), and GPU pinned memory transfers.
- **Outcome**: 8 epochs, 83.6% test accuracy.
- **Figures Generated (5)**:
  1. `01_training_dynamics_dashboard.png`: 4-panel dashboard showing Cross-Entropy Loss, Top-1 Accuracy, Cosine Annealing trajectory, and F1 progression.
  2. `02_confusion_matrices.png`: Dual confusion matrices (Absolute Counts and Normalized Recall).
  3. `03_roc_and_pr_curves.png`: Multi-class One-vs-Rest ROC curves (per-class & Macro AUC) and Precision-Recall curves.
  4. `04_per_class_metrics_bars.png`: Grouped bar chart comparing Precision, Sensitivity, Specificity, and F1-score across all 5 classes.
  5. `05_gradcam_explainability.png`: **Grad-CAM saliency heatmaps** for one test image of each class.

---

### Notebook 3: `03_Model_Training_EfficientNet.ipynb`
- **Focus**: Lightweight compound-scaled architecture (EfficientNet-B0) optimized for point-of-care mobile otoscopes. Utilizes two-stage transfer learning: Stage 1 classifier warmup followed by Stage 2 differential fine-tuning.
- **Outcome**: 10 epochs (4 + 6), 90.5% test accuracy, the best single model.
- **Figures Generated (5)**:
  1. `01_training_dynamics_dashboard.png`: Two-phase training curves (Head Warmup vs. Full Fine-Tuning) and SGDR learning rate schedule.
  2. `02_confusion_matrices.png`: Dual confusion matrices on unseen test set.
  3. `03_roc_and_pr_curves.png`: Multi-class ROC and Precision-Recall diagnostic curves.
  4. `04_sensitivity_vs_specificity.png`: Clinical trade-off between Sensitivity (avoiding missed infections) and Specificity.
  5. `05_gradcam_explainability.png`: MBConv inverted residual attention heatmaps.

---

### Notebook 4: `04_Model_Training_DenseNet.ipynb`
- **Focus**: Densely Connected Convolutional Network (DenseNet-121) promoting direct feature reuse across layers with Step-Decay scheduling.
- **Outcome**: Stopped after 6 epochs, 86.9% test accuracy, lowest ECE of the single networks (0.055).
- **Figures Generated (5)**:
  1. `01_training_dynamics_dashboard.png`: Loss, Accuracy progression, Step-Decay Learning Rate schedule, and F1 dynamics.
  2. `02_confusion_matrices.png`: Dual confusion matrices on test set.
  3. `03_roc_and_pr_curves.png`: Multi-class ROC and PR curves.
  4. `04_per_class_metrics_bars.png`: Per-class diagnostic metrics matrix.
  5. `05_gradcam_explainability.png`: Grad-CAM heatmaps of the last dense block. For Acute Otitis Media they lie on the image corners (see "Known limits").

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
  7. `07_hard_cases_error_analysis.png`: Four different photographs that ResNet-50 or EfficientNet-B0 classified wrongly.

---

### Notebook 6: `06_Ensemble_and_Clinical_Inference_Pipeline.ipynb`
- **Focus**: Multi-model weighted soft voting ensemble and interactive Clinical Decision Support (CDS) pipeline with Shannon entropy uncertainty estimation.
- **Outcome**: 88.5% ensemble test accuracy; automated case report generation with confidence scoring and triage recommendations.
- **Figures Generated (9)**:
  1. `01_ensemble_performance_gain.png`: Accuracy of the ensemble and of each single model.
  2. `02_ensemble_confusion_matrix.png`: Confusion matrix of the ensemble on the test set.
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

### Running the Notebooks
Open JupyterLab or VS Code and run the notebooks in order. Notebooks 2 to 4 load the saved checkpoints from `Models/`. Set `FORCE_TRAIN = True` to train again.

### Repeating the Leak-Free Evaluation
Run the scripts in this order:
```bash
python Retraining/01_grouped_split.py                                   # find copies, build the split
python Retraining/02_train_grouped.py efficientnet --stage1 4 --epochs 10 --patience 3
python Retraining/02_train_grouped.py densenet --epochs 8 --patience 3
python Retraining/02_train_grouped.py resnet50 --epochs 8 --patience 3
python Retraining/03_probe.py                                           # random against grouped folds
python Retraining/04_evaluate.py                                        # metrics and figures
python Retraining/05_error_analysis.py                                  # errors and heatmap analysis
python Retraining/06_install.py                                         # copy models and split into place
```

### Running the Backend
```bash
pip install -r backend/requirements.txt
python backend/test_api.py          # checks all addresses with real images
```
Then start `backend/run_server.ps1`. The service listens on port 8000.
