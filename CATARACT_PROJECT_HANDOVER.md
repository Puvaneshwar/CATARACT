# CATARACT DETECTION SYSTEM - COMPREHENSIVE TECHNICAL HANDOVER

**Document Title:** Automated Cataract Detection System - Technical Handover & Audit Specification  
**Project Type:** Academic Capstone (Semester VI Engineering Project)  
**Workspace Root:** `D:\PROJECTS\cataractdetection\cataract`  
**Audit Date:** 2026-10-21  
**Author / Auditor:** Senior AI/ML Engineer & Systems Specialist  
**Target Audience:** Succeeding AI Assistant / Software Engineering Team  

---

## EXECUTIVE SUMMARY

The **Automated Cataract Detection System** is an end-to-end medical image screening application developed to detect cataract pathologies from ocular photographs. The core AI architecture uses a transfer-learning deep convolutional network based on **EfficientNetB0** (pre-trained on ImageNet) combined with **Platt Scaling (logistic calibration)**, **Youden's J optimal thresholding**, **OpenCV-based image quality gating (Laplacian blur and resolution filtering)**, **Hough-transform/Haar cascade eye localization**, **Grad-CAM explainable AI visualization**, and an interactive single-page **Flask web application** backed by an SQLite audit database.

### System Verification Status at a Glance
- **Core AI Inference:** **IMPLEMENTED AND VERIFIED**. EfficientNetB0 (`cataract_model.h5`, 4.22M parameters) loaded and actively serving predictions.
- **Explainable AI (Grad-CAM):** **IMPLEMENTED AND VERIFIED**. Computes gradients from layer `top_conv` (shape `7x7x1280`), generating a JET heatmap overlay.
- **Web UI & Dashboard:** **IMPLEMENTED AND VERIFIED**. Dark glassmorphic interface with camera live-capture, before/after split slider, scan history, analytics, and PDF export (`html2pdf.js`).
- **Test Suite:** **IMPLEMENTED AND VERIFIED**. 15 out of 15 automated pytest tests passing cleanly.
- **Held-Out Test Performance:** **VERIFIED**. 57 held-out images evaluated with **92.98% Accuracy**, **86.36% Sensitivity**, **97.14% Specificity**, and **0.9390 ROC-AUC**.
- **Hospital Locator Module:** **PARTIALLY IMPLEMENTED (FUNCTIONAL EMBED)**. Uses client-side Google Maps iframe embed (`https://www.google.com/maps?q=eye+hospital...`) with HTML5 geolocation and search input. No Google Places API key required.
- **NLP User Feedback Module:** **NOT IMPLEMENTED**. Planned in project objectives, but no backend route or UI form exists yet in the codebase.

---

## PART 1: PROJECT DIRECTORY & FILE STRUCTURE

```
D:\PROJECTS\cataractdetection\cataract\
├── backend\
│   ├── static\
│   │   ├── style.css                  # Modern glassmorphism stylesheet
│   │   └── scan_*.jpg, gradcam_*.jpg  # Generated scan crops and Grad-CAM overlays
│   ├── templates\
│   │   └── index.html                 # Active single-page application UI (1,051 lines)
│   ├── app.py                         # Primary Flask application entry point (541 lines)
│   ├── gradcam.py                     # Standalone Grad-CAM generator module (110 lines)
│   └── scans.db                       # SQLite database for audit log and settings
├── dataset\                           # Raw dataset (245 cataract, 246 normal)
├── dataset_cropped\                   # Center-cropped images + offline augmentations
├── doc\                               # Academic documentation (PDFs and PPTs)
│   ├── finalpptsem6.pptx              # Presentation slides
│   └── finalsem6.pdf                  # Semester VI final report
├── docs\                              # Technical docs
│   └── cataract_detection_walkthrough.docx
├── frontend\                          # Legacy directory
│   └── index.html                     # OBSOLETE prototype (do not use)
├── tests\
│   └── test_app.py                    # 15 automated tests covering app logic
├── .gitignore                         # Standard git ignore definitions
├── calibration.json                   # Platt scaling parameters & optimal threshold
├── cataract_model.h5                  # Production Keras HDF5 model weights
├── crop_dataset.py                    # Dataset cropping script (has legacy path issue)
├── dataset_base.csv                   # Base image catalog with phash & group_id
├── dataset_base_clean.csv             # Deduplicated clean catalog (372 images)
├── dataset_train_val.csv              # Train/Validation split (315 images)
├── dataset_test.csv                   # Held-out test split (57 images)
├── metrics.json                       # Evaluated metrics on held-out test set
├── requirements.txt                   # Dependency definitions
├── splits.json                        # Predefined train/val/test file list
├── test_model.py                      # Standalone evaluation script
└── train.py                           # 5-fold CV training & calibration pipeline
```

---

## PART 2: PROJECT OBJECTIVES & REQUIREMENT STATUS MATRIX

| Requirement / Planned Feature | Architectural Component | Implementation Status | Evidence / Verification |
|:---|:---|:---:|:---|
| **1. Cataract vs Normal Classification** | Binary classification head on EfficientNetB0 | **IMPLEMENTED AND VERIFIED** | Validated on both cataract (`image_100.png`) and normal (`image_139.png`) test cases. |
| **2. EfficientNetB0 with Transfer Learning** | Pretrained ImageNet weights, frozen backbone | **IMPLEMENTED AND VERIFIED** | Inspected model structure: 166,657 trainable params in head, 4,052,131 frozen in base. |
| **3. Preprocessing (OpenCV)** | Quality gating, blur detection, eye cropping | **IMPLEMENTED AND VERIFIED** | Verified Laplacian variance thresholding and Hough circular pupil localization. |
| **4. Confidence Display** | Calibrated probability mapped to predicted class | **IMPLEMENTED AND VERIFIED** | Verified output confidence reflects predicted class certainty (e.g., 98.6% Cataract, 99.9% Normal). |
| **5. Grad-CAM Explainability** | Layer `top_conv` gradient activation heatmap | **IMPLEMENTED AND VERIFIED** | Live execution produces valid aligned overlay with interactive before/after split slider. |
| **6. Flask Web Application** | REST API + Jinja2 template rendering | **IMPLEMENTED AND VERIFIED** | Running at `http://127.0.0.1:5000` with active routes (`/`, `/predict`, `/api/patients`, `/api/analytics`, `/api/settings`). |
| **7. Image Upload & Result Display** | Web UI with drag-and-drop & live webcam | **IMPLEMENTED AND VERIFIED** | WebRTC camera integration and drag-and-drop file upload verified. |
| **8. Confidence-Based Risk Presentation** | Status badges and medical disclaimer | **IMPLEMENTED AND VERIFIED** | UI presents "Abnormal Finding" or "Clear Finding" with clinical screening disclaimers. |
| **9. Nearby Hospital Discovery** | Google Maps embed | **PARTIALLY IMPLEMENTED (FUNCTIONAL EMBED)** | Zero-key client iframe embed works with location queries; lacks structured REST card data. |
| **10. NLP User Feedback Analysis** | TextBlob sentiment analysis | **NOT IMPLEMENTED** | Absent in both `backend/app.py` and `backend/templates/index.html`. |
| **11. Model Evaluation & Performance** | Test script, confusion matrix, ROC-AUC | **IMPLEMENTED AND VERIFIED** | `test_model.py` and `metrics.json` verified on 57 held-out test images. |
| **12. Integrated Workflow** | Complete pipeline execution | **IMPLEMENTED AND VERIFIED** | User uploads image $\to$ validation $\to$ crop $\to$ inference $\to$ Grad-CAM $\to$ DB save $\to$ UI display. |

---

## PART 3: DATASET AUDIT & PROVENANCE

### 1. Dataset Origin & Raw Counts
- **Identified Source:** Derived from ophthalmic clinical repositories (retina and anterior eye images, related to `yiweichen04-retina_dataset` / `sjchoi86/retina_dataset`).
- **Raw Image Directory (`dataset/`):** 491 total images
  - `dataset/cataract/`: 245 images
  - `dataset/normal/`: 246 images
- **Cropped Directory (`dataset_cropped/`):**
  - `dataset_cropped/cataract/`: 2,450 files (consists of 245 original cropped images + 9 offline augmented copies each: `_aug_0` through `_aug_8`).
  - `dataset_cropped/normal/`: 246 unaugmented cropped images.

### 2. Dataset Cleaning, Deduplication & Leakage Prevention
Initial dataset audits revealed 140 duplicate perceptual hashes (`phash`) caused by multi-frame captures of the same patient eyes. To prevent data leakage:
- Perceptual hashing (`phash`) and MD5 grouping were applied, generating `dataset_base_clean.csv` containing **372 unique, deduplicated images** (148 cataract, 224 normal).
- Augmented images are **strictly excluded** from test evaluation to guarantee benchmark integrity.
- **Split Proportions:**
  - **Train/Validation Set (`dataset_train_val.csv`):** 315 images (84.7%) — 189 normal, 126 cataract.
  - **Held-Out Test Set (`dataset_test.csv`):** 57 images (15.3%) — 35 normal, 22 cataract.
- **Cross-Validation Strategy:** Stratified Group K-Fold (`StratifiedGroupKFold(n_splits=5)`) grouping by `group_id` ensures that identical patient eyes never appear simultaneously in training and validation folds.

---

## PART 4: EFFICIENTNETB0 MODEL & INFERENCE PIPELINE

### 1. Architecture Details
- **Base Architecture:** Keras `EfficientNetB0` pre-trained on ImageNet.
- **Frozen Feature Extractor:** Backbone weights are frozen (`trainable = False`). Backbone outputs a 1280-dimensional feature vector.
- **Classification Head:**
  ```python
  Input(shape=(1280,))
  BatchNormalization(name="batch_normalization")
  Dense(128, activation="relu", name="dense")
  Dropout(0.4, name="dropout")
  Dense(1, activation="sigmoid", name="dense_1")
  ```
- **Parameter Breakdown:**
  - Total Parameters: **4,218,788** (16.09 MB)
  - Trainable Parameters: **166,657** (head only)
  - Non-Trainable Parameters: **4,052,131** (frozen backbone)

### 2. Preprocessing & Calibration Flow
1. **Input:** Eye image (JPEG, PNG, WebP, BMP) uploaded via multipart form.
2. **Quality Gating:**
   - Dimension check: Minimum $100 \times 100$ pixels, maximum $10,000 \times 10,000$ pixels.
   - Blur detection: $Score = \text{Var}(\text{Laplacian}(I_{\text{gray}}))$. Threshold = 60. Images with score $< 60$ rejected as unprocessable (HTTP 422).
3. **Eye Region Localization:**
   - Haar Cascades (`haarcascade_frontalface_default`, `haarcascade_eye`) tested first.
   - For close-up macro eye photos, circular pupil detection via `cv2.HoughCircles` is used to establish a bounded crop around the pupil and iris.
4. **Model Rescaling:** Crop resized to $224 \times 224$, converted to RGB float32. EfficientNetB0 has internal rescaling layers.
5. **Raw Inference:** Model predicts raw logit probability $p_{\text{raw}} \in [0, 1]$.
6. **Platt Scaling (Logistic Calibration):**
   $$\text{logit} = \ln\left(\frac{p}{1 - p}\right)$$
   $$\text{logit}_{\text{cal}} = 0.58417 \times \text{logit} + 0.13139$$
   $$p_{\text{cal}} = \frac{1}{1 + e^{-\text{logit}_{\text{cal}}}}$$
7. **Threshold Decision:** Decision threshold = **0.4460** (optimized via Youden's J statistic on validation ROC).
   - If $p_{\text{cal}} \ge 0.4460 \implies$ **Cataract Detected** (`status`: "Abnormal Finding"). Confidence = $p_{\text{cal}}$.
   - If $p_{\text{cal}} < 0.4460 \implies$ **Normal Finding** (`status`: "Clear Finding"). Confidence = $1.0 - p_{\text{cal}}$.

---

## PART 5: MODEL PERFORMANCE & BENCHMARKS

The model was evaluated against the held-out test set (`dataset_test.csv`, $N = 57$) with the following verified results:

| Metric | Result | Calculation / Notes |
|:---|:---:|:---|
| **Overall Accuracy** | **92.98%** (53/57) | $\frac{TP + TN}{Total}$ |
| **Cataract Sensitivity / Recall** | **86.36%** (19/22) | 19 of 22 cataract cases detected |
| **Cataract Specificity** | **97.14%** (34/35) | 34 of 35 normal cases correctly ruled out |
| **Cataract Precision** | **95.00%** (19/20) | Only 1 false positive out of 20 cataract flags |
| **F1-Score (Cataract)** | **0.9048** | Harmonic mean of precision & recall |
| **Balanced Accuracy** | **91.75%** | $\frac{\text{Sensitivity} + \text{Specificity}}{2}$ |
| **ROC-AUC Score** | **0.9390** | Area under the Receiver Operating Characteristic curve |
| **PR-AUC Score** | **0.9446** | Area under the Precision-Recall curve |

```
                       CONFUSION MATRIX (N = 57)
                        Predicted Normal   Predicted Cataract
    Actual Normal:            34                   1          (TN=34, FP=1)
    Actual Cataract:           3                  19          (FN=3,  TP=19)
```

---

## PART 6: GRAD-CAM EXPLAINABILITY AUDIT

- **Target Conv Layer:** `top_conv` (last convolutional layer of EfficientNetB0, output shape `(None, 7, 7, 1280)`).
- **Gradient Computation:**
  ```python
  grad_model = tf.keras.models.Model(model.inputs, [last_conv_layer.output, model.output])
  with tf.GradientTape() as tape:
      conv_outputs, predictions = grad_model(img_array, training=False)
      loss = predictions[:, 0] if is_cataract else (1.0 - predictions[:, 0])
  grads = tape.gradient(loss, conv_outputs)
  pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
  heatmap = tf.maximum(tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1), 0)
  ```
- **Post-processing:** Normalized to $[0, 1]$, resized to eye crop resolution, color-mapped with `cv2.COLORMAP_JET`, and blended with `cv2.addWeighted` ($\alpha=0.4$ heatmap, $0.6$ image).
- **Alignment:** Overlay is generated strictly on the detected eye crop and served via `/static/gradcam_<uuid>.jpg`.
- **UI Integration:** The web frontend features an interactive before/after split slider allowing clinicians to slide between the raw eye crop and the Grad-CAM heatmap overlay.

---

## PART 7: FLASK BACKEND & WEB UI AUDIT

- **Application Startup:** `.\.venv\Scripts\python.exe backend\app.py`
- **Default Address:** `http://127.0.0.1:5000`
- **Endpoints:**
  - `GET /` — Serves the main UI (`backend/templates/index.html`).
  - `POST /predict` — Accepts multipart form with file `file`. Returns JSON containing diagnosis, confidence, blur scores, crop bbox, image URLs, and Grad-CAM overlay.
  - `GET /api/patients` — Returns SQLite scan history array sorted by date descending.
  - `GET /api/analytics` — Returns aggregate counts, normal percentage, abnormal percentage, and average confidence.
  - `GET, POST /api/settings` — Retrieves and updates application settings (`auto_save` boolean).
- **Error Handling:** Returns 400 for bad input/corrupt files, 415 for unsupported extensions, 422 for quality/blur rejection, 413 for files $> 10$ MB, and 500 for internal errors.
- **Report Generation:** UI includes a "Download PDF Report" button powered by client-side `html2pdf.js`, generating clinical summary sheets with scan images and metadata.

---

## PART 8: CONFIDENCE & RISK PRESENTATION AUDIT

- **Confidence Source:** Derived from calibrated Platt scaling probability ($p_{\text{cal}}$).
- **Presentation Rule:**
  - If diagnosed as Cataract: Displayed confidence = $p_{\text{cal}} \times 100\%$. Badge: "Abnormal Finding".
  - If diagnosed as Normal: Displayed confidence = $(1 - p_{\text{cal}}) \times 100\%$. Badge: "Clear Finding".
- **Medical Disclaimer:** The UI prominently specifies:
  > *"Preliminary AI screening output using deep learning (EfficientNetB0). Not a clinical diagnosis. Arrange an ophthalmology evaluation for comprehensive examination."*

---

## PART 9: NEARBY HOSPITAL DISCOVERY AUDIT

- **Current Architecture:** Implemented in `backend/templates/index.html` (lines 199–207, 725–745).
- **Service Used:** Google Maps embed iframe (`https://www.google.com/maps?q=eye+hospital+near+...&output=embed`).
- **API Key Requirement:** **None required**. The standard iframe embed is zero-key and zero-cost.
- **Location Acquisition:**
  - Primary: HTML5 Geolocation API (`navigator.geolocation.getCurrentPosition`) querying coordinates.
  - Fallback: Manual text input field accepting city name or PIN code.
- **Trigger Condition:** Automatically displays when an abnormal finding (cataract) is detected.

---

## PART 10: NLP FEEDBACK MODULE AUDIT

- **Current Status:** **NOT IMPLEMENTED**.
- **Missing Elements:**
  - `textblob` is not in `requirements.txt`.
  - No feedback route in `backend/app.py`.
  - No feedback submission card/modal in `backend/templates/index.html`.
  - No feedback table in SQLite database.
- **Recommended Implementation for the Next AI:**
  1. Add `textblob` to dependencies.
  2. In `backend/app.py`, initialize a `feedback` table in `scans.db`:
     ```sql
     CREATE TABLE IF NOT EXISTS user_feedback (
         id INTEGER PRIMARY KEY AUTOINCREMENT,
         timestamp TEXT NOT NULL,
         user_comment TEXT NOT NULL,
         sentiment_polarity REAL NOT NULL,
         sentiment_subjectivity REAL NOT NULL,
         sentiment_label TEXT NOT NULL
     );
     ```
  3. Add `POST /api/feedback` accepting `{comment: string}`. Compute `blob = TextBlob(comment)`, determine sentiment (`Positive`, `Neutral`, `Negative`), save to database, and return JSON.
  4. Add a feedback modal in `backend/templates/index.html`.

---

## PART 11: ENVIRONMENT, DEPENDENCIES & REPRODUCIBILITY GUIDE

### 1. Prerequisites
- **OS:** Windows 10/11 (or Linux/macOS with path adjustments)
- **Python:** Python 3.10 to 3.13 (Python 3.13.5 verified)

### 2. Installation & Setup Instructions
```bash
# 1. Clone/navigate to project directory
cd D:\PROJECTS\cataractdetection\cataract

# 2. Activate existing virtual environment (or create a new one)
.\.venv\Scripts\Activate.ps1

# 3. Ensure required dependencies are installed
pip install -r requirements.txt

# 4. Verify test suite
python -m pytest

# 5. Start the web application
python backend/app.py
```
Open browser at: `http://127.0.0.1:5000`

---

## PART 12: TEST SUMMARY & VALIDATION RESULTS

- **Pytest Suite (`pytest tests/test_app.py`):** 15 tests executed, **15 passed (100%)**.
- **Evaluation Script (`test_model.py`):** Evaluated 57 test images, **0 errors, 92.98% Accuracy, 0.9390 ROC-AUC**.
- **Live Inference Smoke Test:**
  - Cataract sample (`image_100.png`): Diagnosed as Cataract Detected (98.6% confidence). Grad-CAM generated.
  - Normal sample (`image_139.png`): Diagnosed as Normal Finding (99.98% confidence).
  - Low-resolution sample (`image_100.png` normal, $69 \times 69$px): Correctly rejected with HTTP 422.

---

## PART 13: PRIORITIZED REMAINING WORK FOR NEXT AI ASSISTANT

1. **Top Priority 1 (P2 - Feature Completion): Implement NLP Feedback Module.**
   - Install `textblob`.
   - Add SQLite table `user_feedback` and route `POST /api/feedback`.
   - Add Feedback Modal in `backend/templates/index.html`.
2. **Top Priority 2 (P1 - Portability): Fix hardcoded paths in `crop_dataset.py`.**
   - Replace `D:/cataract/dataset` with `os.path.join(BASE_DIR, "dataset")`.
3. **Top Priority 3 (P3 - Academic Documentation & Cleanup): Clean up documentation & archive legacy files.**
   - Update repository `README.md` to reflect real architecture, setup steps, and performance metrics.
   - Archive obsolete `frontend/index.html` and empty `backend/recovered_app.py`.
   - Align Semester VI presentation slides with genuine experimental numbers ($92.98\%$ accuracy, $86.36\%$ sensitivity, $97.14\%$ specificity).

---

## PART 14: ACADEMIC & CAPSTONE PRESENTATION HANDOVER

### 1. Title & Problem Statement
- **Title:** Automated Cataract Detection System Using Deep Learning and Explainable Artificial Intelligence.
- **Problem Statement:** Cataracts remain the world's leading cause of reversible blindness. In rural and underserved settings, specialist ophthalmic examinations are often inaccessible until advanced stages.
- **Proposed Solution:** A rapid, low-cost screening prototype using deep transfer learning (EfficientNetB0) and computer vision quality filters to assist primary care practitioners with explainable diagnostic evidence (Grad-CAM heatmaps).
- **SDG Alignment:** Directly supports **UN Sustainable Development Goal 3: Good Health and Well-being (Target 3.8: Universal health coverage and quality healthcare services)**.

---

## PART 15: VERIFICATION STATEMENT & SIGN-OFF

This handover report is based entirely on reproducible code inspection, automated unit tests, and live server execution within the workspace `D:\PROJECTS\cataractdetection\cataract`. No code was rewritten, no models were retrained, and no experimental statistics were fabricated.
