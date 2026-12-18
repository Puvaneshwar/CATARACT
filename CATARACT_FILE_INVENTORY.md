# CATARACT DETECTION PROJECT - COMPLETE FILE INVENTORY

**Audit Date:** 2026-10-21  
**Auditor:** Senior AI/ML & Computer Vision Engineer  
**Workspace Root:** `D:\PROJECTS\cataractdetection\cataract`

---

## 1. Primary Source & Application Files

| File Path | Purpose | Key Functions / Classes / Routes | Dependencies | Status | Evidence & Notes |
|:---|:---|:---|:---|:---|:---|
| `backend/app.py` | Core Flask application, inference pipeline, preprocessing, Grad-CAM generation, SQLite logging, and REST API | `home()` (`GET /`), `predict()` (`POST /predict`), `patients()` (`GET /api/patients`), `analytics()` (`GET /api/analytics`), `settings()` (`GET, POST /api/settings`), `detect_eye_crop()`, `check_image_quality()`, `calibrate_probability()`, `generate_gradcam()`, `init_db()`, `save_scan()` | Flask, OpenCV, NumPy, TensorFlow, SQLite3, `cataract_model.h5`, `calibration.json`, `backend/templates/index.html` | **IMPLEMENTED AND VERIFIED** | Verified active server listening on port 5000. 15/15 unit tests pass. Live POST to `/predict` executed and returned HTTP 200 with calibrated inference and Grad-CAM. |
| `backend/gradcam.py` | Standalone CLI & helper module for generating Grad-CAM class activation overlays | `generate_gradcam(image_path, output_path, target_class)` | TensorFlow, OpenCV, NumPy, `cataract_model.h5` | **IMPLEMENTED AND VERIFIED** | Executed CLI smoke test on `dataset_cropped/cataract/image_100.png`. Generated valid `(400, 400, 3)` overlay at `gradcam_output.jpg`. |
| `backend/templates/index.html` | Modern clinical dark/glassmorphic single-page web UI | Single-page UI with Live Camera Capture (WebRTC), Drag & Drop upload, Before/After image slider, Grad-CAM toggle, Nearby Hospitals iframe, Patient Scan History table, Analytics KPI dashboard, and PDF report export (`html2pdf.js`) | HTML5, CSS3, FontAwesome 6, Google Fonts (Outfit), `html2pdf.js`, Backend API endpoints | **IMPLEMENTED AND VERIFIED** | Verified rendered via `GET /`. Matches all backend JSON responses. Contains hospital iframe embed (`https://www.google.com/maps?q=eye+hospital...`). Note: No NLP feedback widget present. |
| `backend/static/style.css` | Comprehensive stylesheet for web application | CSS custom variables, glassmorphic layout, split-slider styles, badge styling, animations, responsive media queries | None | **IMPLEMENTED AND VERIFIED** | Successfully loaded by browser on `GET /static/style.css`. |
| `backend/scans.db` | SQLite database storing audit history and system settings | Tables: `patient_scans` (scan_id, timestamp, diagnosis, status, confidence, is_normal, quality_status), `app_settings` (name, value) | SQLite3, `backend/app.py` | **IMPLEMENTED AND VERIFIED** | Verified contains 63 historical scan records. Queried via `/api/analytics` and `/api/patients`. |
| `train.py` | Deep learning training, 5-fold cross-validation, feature extraction, Platt scaling calibration, and model assembly script | `load_dataset()`, `build_head()`, `main()` | TensorFlow (Keras EfficientNetB0), scikit-learn, OpenCV, pandas, numpy | **IMPLEMENTED AND VERIFIED** | Complete pipeline script using ImageNet weights, StratifiedGroupKFold (preventing patient/hash leakage), Platt scaling, and Youden's J threshold optimization. |
| `test_model.py` | Standalone evaluation script for held-out test set (`dataset_test.csv`) | Standalone evaluation pipeline generating classification report, confusion matrix, ROC-AUC, and prediction variance | TensorFlow, scikit-learn, pandas, OpenCV, numpy | **IMPLEMENTED AND VERIFIED** | Executed in audit. Evaluated 57 held-out test images with 0 errors. Yielded 92.98% accuracy, 0.9390 ROC-AUC. |
| `crop_dataset.py` | Utility script to crop eye regions from raw dataset images | Center-crop loop iterating over `["cataract", "normal"]` | OpenCV, glob, os | **PARTIALLY BROKEN (PATH ISSUE)** | Uses hardcoded legacy path `D:/cataract/dataset` and `D:/cataract/dataset_cropped`. Not portable without editing paths to relative workspace paths. |
| `tests/test_app.py` | Comprehensive Pytest automated test suite | 15 test functions testing calibration math, fallbacks, cataract/normal predictions, edge rejection (blur, resolution, corrupt, missing), eye cropping, settings round-trip, database persistence | pytest, backend.app, cv2, numpy | **IMPLEMENTED AND VERIFIED** | 15/15 tests passing cleanly in 42.6s. |

---

## 2. Model & Artifact Files

| File Path | Format / Size | Description | Dependencies | Status |
|:---|:---|:---|:---|:---|
| `cataract_model.h5` | Keras HDF5 / 16.8 MB | Trained EfficientNetB0 binary classifier with frozen backbone, BatchNormalization, Dense(128, relu), Dropout(0.4), Dense(1, sigmoid). Total parameters: 4,218,788. | TensorFlow 2.16+ / 2.20.0 | Verified loads cleanly and performs inference in ~200-500ms on CPU. |
| `cataract_model.h5.bak` | Keras HDF5 / 18.1 MB | Previous/backup model weights. | - | Preserved backup. |
| `calibration.json` | JSON / 156 bytes | Platt scaling parameters (`coef`: 0.58417, `intercept`: 0.13139, `optimal_threshold`: 0.44596, `positive_class`: "cataract") | Used by `backend/app.py`, `train.py`, `test_model.py` | Verified active and verified mathematically by unit tests. |
| `metrics.json` | JSON / 511 bytes | Stored evaluation metrics on held-out test set (57 images, 92.98% acc, 86.36% sens, 97.14% spec, 0.9390 AUC) | Used for reporting | Verified matches `test_model.py` output exactly. |
| `splits.json` | JSON / 19.9 KB | Predefined train, validation, and test split file paths | Dataset inspection | Verified matches dataset file paths. |

---

## 3. Dataset & Metadata Files

| File Path | Rows / Files | Description | Verification Status |
|:---|:---|:---|:---|
| `dataset/` | 491 images | Original raw eye images (`cataract`: 245, `normal`: 246) | Present and accessible. |
| `dataset_cropped/` | 2,696 images | Cropped images (`cataract`: 2,450 including 10x offline augmentations `_aug_0` to `_aug_8`; `normal`: 246 unaugmented) | Present. Clean splits only reference original unaugmented files. |
| `dataset_base.csv` | 491 rows | Base metadata catalog with perceptual hashes (`phash`) and group IDs | Verified. Contains 140 duplicate phashes. |
| `dataset_base_clean.csv` | 372 rows | Deduplicated and filtered dataset (148 cataract, 224 normal) | Verified. Removes near-identical duplicates to prevent data leakage. |
| `dataset_train_val.csv` | 315 rows | Clean training & validation split (189 normal, 126 cataract) | Verified. Used by `train.py` with 5-fold Stratified Group K-Fold. |
| `dataset_test.csv` | 57 rows | Independent held-out test set (35 normal, 22 cataract) | Verified. Used by `train.py` and `test_model.py`. |

---

## 4. Documentation & Secondary Files

| File Path | Description | Current State |
|:---|:---|:---|
| `README.md` | Minimal 10-line Markdown mentioning external GitHub repository `retina_dataset` | Minimal legacy stub. Needs replacement by comprehensive handover. |
| `requirements.txt` | Core package dependencies (`Flask==2.3.3`, `numpy==2.2.6`, `opencv-python==4.12.0.88`, `tensorflow==2.20.0`, `pandas==2.3.1`, `scikit-learn==1.7.1`, `matplotlib==3.10.5`, `pytest==9.1.1`) | Accurate for current environment. Missing `textblob` if NLP is to be implemented. |
| `frontend/index.html` | Legacy prototype HTML (71 lines) expecting `data.result` from backend | **OBSOLETE / UNUSED**. The active app serves `backend/templates/index.html`. `frontend/index.html` is an abandoned early mockup. |
| `backend/recovered_app.py` | 0-byte empty file | **UNUSED STUB**. Can be ignored. |
| `backend/recovered_app_lines.txt` | 42.9 KB recovered text log | Unused scratch artifact from earlier development. |
| `doc/finalsem6.pdf`, `sem6report.pdf`, `finalpptsem6.pptx` | Semester VI academic reports and presentations | Reference documents for academic requirements. |
| `docs/cataract_detection_walkthrough.docx` | Technical walkthrough document | Available in `docs/`. |
