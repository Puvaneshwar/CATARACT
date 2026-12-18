# Automated Cataract Detection System Using EfficientNetB0 and Grad-CAM

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/)
[![TensorFlow 2.20](https://img.shields.io/badge/TensorFlow-2.20-orange.svg)](https://tensorflow.org/)
[![Flask 2.3](https://img.shields.io/badge/Flask-2.3.3-green.svg)](https://flask.palletsprojects.com/)
[![Tests Passing](https://img.shields.io/badge/pytest-22%20passed-brightgreen.svg)](https://docs.pytest.org/)

An end-to-end medical computer vision screening system developed to detect cataract pathologies from ocular photographs. The system integrates deep transfer learning (**EfficientNetB0**), **Platt scaling probability calibration**, **Laplacian blur image quality gating**, **circular Hough transform eye localization**, **Grad-CAM explainable AI visualizations**, a **Flask REST API**, and a modern **single-page clinical web interface** with **NLP-based user feedback analysis**.

---

## 1. Project Overview & Objectives

Cataracts are the world's leading cause of reversible visual impairment. In many primary healthcare and rural settings, access to trained ophthalmologists with specialized slit-lamp biomicroscopes is severely limited.

The primary objectives of this system are:
1. **Automated Binary Screening:** Rapidly categorize eye photographs into **Normal** or **Cataract Detected**.
2. **Deep Transfer Learning:** Leverage ImageNet-pretrained representations via a frozen **EfficientNetB0** backbone with custom classification head.
3. **Robust Quality Gating:** Prevent false diagnoses by rejecting excessively blurry, corrupted, sub-resolution, or out-of-focus captures using OpenCV.
4. **Calibrated Confidence:** Apply Platt scaling (logistic regression) so output probabilities correspond to reliable confidence scores.
5. **Explainable AI (Grad-CAM):** Provide transparent, visual proof of feature activations on the lens region using Gradient-weighted Class Activation Mapping.
6. **Clinical Web Workspace:** Deliver a responsive, single-page clinician interface with live webcam support, before/after split slider, patient scan audit logs, analytics dashboard, PDF report export, and hospital routing.
7. **NLP User Feedback:** Analyze user and clinician feedback in real-time using TextBlob sentiment analysis.

---

## 2. System Architecture & Data Flow

```
[User Image Upload / Webcam]
            │
            ▼
┌──────────────────────────────────────┐
│       1. OpenCV Quality Gate         │
│  - Dim check (min 100x100)           │
│  - Blur check (Laplacian Var >= 60)  │
└──────────────────┬───────────────────┘
                   │ Pass
                   ▼
┌──────────────────────────────────────┐
│      2. Eye Region Localization      │
│  - Haar Cascade / Circular Hough     │
│  - Bounded pupil & iris crop         │
└──────────────────┬───────────────────┘
                   │ Crop (224x224 RGB)
                   ▼
┌──────────────────────────────────────┐
│    3. EfficientNetB0 Inference       │
│  - Frozen backbone (1280 features)   │
│  - BN -> Dense(128) -> Dropout(0.4)  │
│  - Output Sigmoid Logit              │
└──────────────────┬───────────────────┘
                   │ Raw Probability
                   ▼
┌──────────────────────────────────────┐
│   4. Platt Scaling & Calibration     │
│  - Logit shift & scale (calib.json)  │
│  - Youden's J Threshold (0.4460)     │
└──────────────────┬───────────────────┘
                   │
         ┌─────────┴─────────┐
         ▼                   ▼
┌─────────────────┐ ┌─────────────────┐
│ 5. Grad-CAM XAI │ │ 6. DB History   │
│ - top_conv grads│ │ - SQLite logging│
│ - JET overlay   │ │ - Analytics KPIs│
└────────┬────────┘ └────────┬────────┘
         │                   │
         └─────────┬─────────┘
                   ▼
┌──────────────────────────────────────┐
│     7. Web UI & Clinical Report      │
│  - Before/After split slider         │
│  - Nearby eye hospital discovery     │
│  - PDF report download               │
│  - Real-time NLP feedback module     │
└──────────────────────────────────────┘
```

---

## 3. Technology Stack

- **Deep Learning Framework:** TensorFlow 2.20.0, Keras
- **Computer Vision:** OpenCV (`opencv-python` 4.12.0.88), NumPy 2.2.6
- **Data Science & Evaluation:** scikit-learn 1.7.1, pandas 2.3.1, matplotlib 3.10.5
- **Natural Language Processing:** TextBlob 0.20.1 (NLTK-backed sentiment engine)
- **Backend Framework:** Flask 2.3.3, Werkzeug, SQLite3
- **Frontend Technologies:** HTML5, CSS3 (Glassmorphism layout), Vanilla JavaScript, FontAwesome 6, Google Fonts (`Outfit`), `html2pdf.js`
- **Testing & Verification:** Pytest 9.1.1

---

## 4. Dataset Provenance & Clean Partitioning

The system was developed and validated using anterior segment eye photography:
- **Raw Directory (`dataset/`):** 491 total raw eye images (245 cataract, 246 normal).
- **Perceptual Deduplication:** Analysis revealed 140 duplicate captures from multi-frame acquisitions. Perceptual hashing (`phash`) and grouping were used to construct `dataset_base_clean.csv`, yielding **372 unique, verified images** (148 cataract, 224 normal).
- **Train / Validation Split (`dataset_train_val.csv`):** 315 images (189 normal, 126 cataract). Evaluated using 5-fold Stratified Group K-Fold (`StratifiedGroupKFold`) grouping by patient `group_id` to prevent cross-fold data leakage.
- **Held-Out Test Set (`dataset_test.csv`):** 57 independent images (35 normal, 22 cataract).

> **Integrity Note:** Offline augmented images (`dataset_cropped/cataract/image_*_aug_*.png`) were strictly isolated and **excluded** from all validation and test partitions.

---

## 5. Model Architecture & Training Methodology

### Model Topology (`EfficientNetB0_Cataract`)
- **Backbone:** EfficientNetB0 pretrained on ImageNet (weights frozen).
- **Pooling:** GlobalAveragePooling2D extracting a 1,280-dimensional feature vector.
- **Classification Head:**
  - `BatchNormalization(name="batch_normalization")` (5,120 params)
  - `Dense(128, activation="relu", name="dense")` (163,968 params)
  - `Dropout(0.4, name="dropout")`
  - `Dense(1, activation="sigmoid", name="dense_1")` (129 params)
- **Parameter Summary:**
  - **Total Parameters:** 4,218,788 (16.09 MB)
  - **Trainable Parameters:** 166,657 (651.0 KB)
  - **Non-Trainable Parameters:** 4,052,131 (15.46 MB)

### Calibration & Threshold Selection
1. **Raw Logit Mapping:** Raw sigmoid output is transformed back to log-odds: $\text{logit} = \ln(p / (1 - p))$.
2. **Platt Scaling:** Logistic regression fit to out-of-fold validation log-odds yields calibration parameters (`calibration.json`):
   - Coefficient ($\beta_1$): `0.5842`
   - Intercept ($\beta_0$): `0.1314`
3. **Optimal Threshold:** Evaluated via Youden's J statistic ($J = \text{Sensitivity} + \text{Specificity} - 1$) on the validation ROC curve:
   - **Decision Threshold:** **0.4460**
   - $p_{\text{cal}} \ge 0.4460 \implies$ **Cataract Detected**
   - $p_{\text{cal}} < 0.4460 \implies$ **Normal Finding**

---

## 6. Empirical Evaluation Results

Re-executed on the 57 independent held-out test images (`test_model.py`):

| Evaluation Metric | Cataract Class (1) | Normal Class (0) | Overall Benchmark |
|:---|:---:|:---:|:---:|
| **Sample Support** | 22 | 35 | **57** |
| **Precision** | 0.9500 (95.0%) | 0.9189 (91.9%) | 0.9345 |
| **Recall / Sensitivity** | 0.8636 (86.4%) | 0.9714 (97.1%) | 0.9175 |
| **Specificity** | 0.9714 (97.1%) | 0.8636 (86.4%) | 0.9175 |
| **F1-Score** | 0.9048 | 0.9444 | 0.9246 |
| **Accuracy** | - | - | **92.98% (53 / 57)** |
| **Balanced Accuracy** | - | - | **91.75%** |
| **ROC-AUC Score** | - | - | **0.9390** |
| **PR-AUC Score** | - | - | **0.9446** |

### Confusion Matrix
```
                    Predicted Normal (0)   Predicted Cataract (1)
Actual Normal (0):           34                     1   (TN=34, FP=1)
Actual Cataract (1):          3                    19   (FN=3,  TP=19)
```

---

## 7. Explainable AI (Grad-CAM)

To provide transparency, the system extracts activation maps from the final convolutional layer:
- **Layer:** `top_conv` (Output shape: `(None, 7, 7, 1280)`).
- **Gradients:** Computed via `tf.GradientTape` for the predicted class logit.
- **Pooling & Activation:** Channel-wise average pooling weights the 1,280 feature maps, followed by ReLU thresholding.
- **Overlay:** The heatmap is normalized, upsampled to the eye crop dimensions, colorized via OpenCV `COLORMAP_JET`, and alpha-blended ($\alpha=0.4$) over the image.
- **Interactive UI:** Users can compare the original eye crop and the Grad-CAM activation using an interactive split slider in the web app.

---

## 8. REST API Documentation

### `POST /predict`
Screen an uploaded eye image.
- **Request:** `multipart/form-data` with key `file`.
- **Validation:** Supported formats (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`), max size 10 MB, min dimensions $100 \times 100$, Laplacian blur variance $\ge 60$.
- **Response (200 OK):**
  ```json
  {
    "diagnosis": "Cataract Detected",
    "status": "Abnormal Finding",
    "confidence": 0.9860,
    "cataract_probability": 0.9860,
    "normal_probability": 0.0140,
    "is_cataract": true,
    "is_normal": false,
    "blur_score": 1317.43,
    "crop_bbox": [50, 6, 350, 394],
    "detection_method": "closeup_hough",
    "cropped_img": "/static/scan_d395f6.jpg",
    "heatmap": "/static/gradcam_d395f6.jpg",
    "heatmap_available": true,
    "observation": "Lens opacity/cataract features detected by screening model...",
    "suggestion": "Arrange an ophthalmology evaluation for comprehensive examination."
  }
  ```

### `POST /api/feedback`
Submit user review comments for NLP sentiment analysis.
- **Request:** `application/json`
  ```json
  { "comment": "The scan was fast and the Grad-CAM clearly highlighted the nuclear cataract." }
  ```
- **Validation:** String length between 1 and 1,000 characters.
- **Response (201 Created):**
  ```json
  {
    "status": "success",
    "feedback_id": 1,
    "sentiment": "Positive",
    "polarity": 0.5000,
    "subjectivity": 0.6722,
    "message": "Thank you for your feedback! Your submission has been processed."
  }
  ```

### `GET /api/feedback`
Retrieve recent feedback submissions and sentiment scores.

### `GET /api/patients`
Retrieve history of anonymized patient scans stored in SQLite.

### `GET /api/analytics`
Retrieve screening metrics: total scans, normal percentage, abnormal percentage, and average confidence score.

### `GET /api/hospitals`
Query nearby eye hospital maps and navigation links.

---

## 9. Installation & Execution Guide

### Prerequisites
- Windows 10/11 (or Linux/macOS with path adjustments)
- Python 3.10 to 3.13 (Python 3.13.5 verified)

### Windows Setup Commands

```powershell
# 1. Navigate to project root
cd D:\PROJECTS\cataractdetection\cataract

# 2. Activate Python virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install required dependencies
pip install -r requirements.txt

# 4. Run automated test suite (22 unit & integration tests)
python -m pytest

# 5. Run standalone model evaluation on held-out test set
python test_model.py

# 6. Launch Flask web application
python backend/app.py
```

Open your web browser and navigate to:
**`http://127.0.0.1:5000`**

---

## 10. Workspace Directory Layout

```
D:\PROJECTS\cataractdetection\cataract\
├── backend/
│   ├── static/                    # CSS, images, and generated scan outputs
│   ├── templates/
│   │   └── index.html             # Single-page glassmorphism clinical web application
│   ├── app.py                     # Primary Flask server and REST API
│   ├── gradcam.py                 # Standalone Grad-CAM generator
│   └── scans.db                   # SQLite database (scans, settings, feedback)
├── dataset/                       # Raw eye image dataset (cataract, normal)
├── dataset_cropped/               # Center-cropped images
├── doc/                           # Presentation slides and project report PDFs
├── docs/                          # Technical walkthrough documentation
├── tests/
│   └── test_app.py                # 22 automated tests (pytest)
├── calibration.json               # Platt scaling calibration parameters
├── cataract_model.h5              # Trained Keras EfficientNetB0 binary classifier
├── crop_dataset.py                # Portable dataset center-cropping utility
├── dataset_base_clean.csv         # Deduplicated image catalog (372 images)
├── dataset_train_val.csv          # Training/Validation split (315 images)
├── dataset_test.csv               # Held-out test set (57 images)
├── metrics.json                   # Verified evaluation benchmark metrics
├── requirements.txt               # Pinned package dependencies
├── test_model.py                  # Test evaluation script
└── train.py                       # 5-fold CV training pipeline
```

---

## 11. Known Limitations & Medical Disclaimer

> **IMPORTANT MEDICAL DISCLAIMER:**  
> This software is an **experimental computer vision screening prototype** intended for academic demonstration and decision-support exploration. It **does not constitute a medical device** and must **not** replace a comprehensive clinical examination performed by a licensed optometrist or ophthalmologist.

### Limitations:
1. **Screening vs. Grading:** The current model classifies binary presence of cataract (Normal vs. Cataract) and does not yet grade cataract stages (Nuclear, Cortical, Posterior Subcapsular).
2. **Close-Up Photography:** Image quality checks reject photographs with Laplacian variance $< 60$ or dimensions $< 100 \times 100$px; proper focus and illumination are essential.
3. **External Hospital Data:** Hospital discovery relies on client-side Google Maps embeds and geolocation; offline usage requires manual connectivity.
