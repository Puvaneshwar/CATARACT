# CATARACT DETECTION PROJECT - TEST & VERIFICATION REPORT

**Date of Execution:** 2026-10-21  
**Environment:** Python 3.13.5 (Windows 64-bit), TensorFlow 2.20.0, Flask 2.3.3, Pytest 9.1.1  
**Auditor:** Senior AI/ML & Software Testing Engineer  

---

## 1. Automated Test Suite Summary (`pytest tests/test_app.py`)

- **Execution Command:** `.\.venv\Scripts\python.exe -m pytest`
- **Total Tests Collected:** 15
- **Passed:** 15 (100%)
- **Failed:** 0
- **Duration:** 42.62 seconds

### Test Execution Details

| Test ID | Test Name | Target Component | Input / Scenario | Expected Outcome | Actual Outcome | Status |
|:---|:---|:---|:---|:---|:---|:---|
| T-01 | `test_class_mapping_and_positive_class` | `backend/app.py` | Global constant check | `MODEL_POSITIVE_CLASS == 'cataract'` | Confirmed | **PASS** |
| T-02 | `test_calibration_log_odds_math` | `backend/app.py:calibrate_probability` | Raw probability 0.7 with mock scale/shift | Exact Platt scaling logit transformation | Numerically exact within `1e-4` | **PASS** |
| T-03 | `test_calibration_fallback_when_file_unavailable` | `backend/app.py:calibrate_probability` | Missing `calibration.json` | Fallback to raw score & default threshold 0.5 | Returned (0.65, 0.5) | **PASS** |
| T-04 | `test_threshold_based_diagnosis_cataract_and_normal` | `backend/app.py:calibrate_probability` | Scores 0.85 and 0.15 across threshold | High score gives Cataract; Low score gives Normal with inverted confidence | Cataract: 0.85; Normal: 0.85 | **PASS** |
| T-05 | `test_predict_both_sides_of_threshold` | `backend/app.py:predict` (Flask Client) | Mock model output 0.90 vs 0.10 | HTTP 200, "Cataract Detected" vs "Normal Finding" | Correct labels and flags (`is_normal`, `is_cataract`) | **PASS** |
| T-06 | `test_missing_upload_is_rejected` | `backend/app.py:predict` | Empty POST without file payload | HTTP 400 with "Please select an image to analyze." | HTTP 400 returned | **PASS** |
| T-07 | `test_predict_rejects_corrupt_image` | `backend/app.py:predict` | Non-image bytes (`b"not an image"`) with `.jpg` name | HTTP 400 with error mentioning "corrupted" | HTTP 400 returned | **PASS** |
| T-08 | `test_predict_rejects_unsupported_extension` | `backend/app.py:predict` | Upload `.txt` file | HTTP 415 with "Unsupported image format." | HTTP 415 returned | **PASS** |
| T-09 | `test_quality_rejects_small_images` | `backend/app.py:check_image_quality` | Sub-100px image `(99, 100, 3)` | Quality rejected due to low resolution | Rejected with resolution warning | **PASS** |
| T-10 | `test_quality_rejects_blurry_images` | `backend/app.py:check_image_quality` | Flat gray image (Laplacian variance ~ 0.0) | Quality rejected due to blur (< threshold 60) | Rejected with blur warning | **PASS** |
| T-11 | `test_closeup_detection_returns_bounded_eye_crop` | `backend/app.py:detect_eye_crop` | Real static eye image (`scan_624a1625d95e...jpg`) | Circle Hough transform returns bounded non-trivial bbox | Bounded crop extracted via `closeup_hough` | **PASS** |
| T-12 | `test_gradcam_failure_does_not_crash_prediction` | `backend/app.py:predict` | Mock Grad-CAM returning `None` | Endpoint still succeeds (HTTP 200) with `heatmap: null` | Prediction returned gracefully | **PASS** |
| T-13 | `test_settings_validate_boolean_and_round_trip` | `backend/app.py:settings` | String `"false"` (invalid) vs boolean `False` | Reject string (HTTP 400); Accept boolean (HTTP 200) and persist | Validated and persisted | **PASS** |
| T-14 | `test_database_persistence_and_analytics` | `backend/app.py:save_scan`, `/api/patients`, `/api/analytics` | Save Cataract and Normal scans into SQLite | Verify `/api/patients` has 2 entries; `/api/analytics` has 50% normal | Exact JSON metrics verified | **PASS** |
| T-15 | `test_regression_no_all_normal_prediction` | `backend/app.py:calibrate_probability` | Test high probability (0.95) cannot flip to Normal | High probability must be diagnosed as Cataract | Inversion prevented | **PASS** |

---

## 2. Held-Out Test Set Evaluation (`test_model.py`)

- **Script:** `test_model.py`
- **Model File:** `cataract_model.h5`
- **Test Dataset:** `dataset_test.csv` (57 independent held-out images)
- **Calibration File:** `calibration.json` (`coef: 0.5842`, `intercept: 0.1314`, `threshold: 0.4460`)

### Quantitative Results

| Metric | Cataract Class (Positive) | Normal Class (Negative) | Overall / Macro Avg |
|:---|:---:|:---:|:---:|
| **Support (Sample Count)** | 22 | 35 | **57** |
| **Precision** | 0.9500 (95.0%) | 0.9189 (91.9%) | 0.9345 |
| **Recall / Sensitivity** | 0.8636 (86.4%) | 0.9714 (97.1%) | 0.9175 |
| **Specificity** | 0.9714 (97.1%) | 0.8636 (86.4%) | 0.9175 |
| **F1-Score** | 0.9048 | 0.9444 | 0.9246 |
| **Overall Accuracy** | - | - | **0.9298 (92.98%)** |
| **Balanced Accuracy** | - | - | **0.9175 (91.75%)** |
| **ROC-AUC Score** | - | - | **0.9390** |
| **PR-AUC Score** | - | - | **0.9446** |

### Confusion Matrix
```
                    Predicted Normal (0)   Predicted Cataract (1)
Actual Normal (0):           34                     1   (TN=34, FP=1)
Actual Cataract (1):          3                    19   (FN=3,  TP=19)
```

---

## 3. End-to-End Live System Smoke Tests

| Test Case | Method & URL | Test Payload | Response Code | Verified Behavior | Status |
|:---|:---|:---|:---:|:---|:---:|
| **Server Health** | `GET http://127.0.0.1:5000` | None | 200 OK | Glassmorphic UI rendered completely | **PASS** |
| **Analytics Endpoint** | `GET http://127.0.0.1:5000/api/analytics` | None | 200 OK | Returned total scans, percentages, and avg confidence from SQLite | **PASS** |
| **Patient History Endpoint** | `GET http://127.0.0.1:5000/api/patients` | None | 200 OK | Returned array of scan objects sorted by date DESC | **PASS** |
| **Inference on Cataract Image** | `POST http://127.0.0.1:5000/predict` | `dataset_cropped/cataract/image_100.png` | 200 OK | `diagnosis`: "Cataract Detected", `status`: "Abnormal Finding", `confidence`: 98.6%, `heatmap`: `/static/gradcam_...jpg`, `is_cataract`: true | **PASS** |
| **Inference on Normal Image** | `POST http://127.0.0.1:5000/predict` | `dataset_cropped/normal/image_139.png` | 200 OK | `diagnosis`: "Normal Finding", `status`: "Clear Finding", `confidence`: 99.98%, `is_cataract`: false, `is_normal`: true | **PASS** |
| **Sub-100px Low-Res Rejection** | `POST http://127.0.0.1:5000/predict` | `dataset_cropped/normal/image_100.png` (69x69px) | 422 Unprocessable | Correctly rejected with message: "Image resolution is too low; use an image at least 100x100 pixels." | **PASS** |
| **Standalone Grad-CAM** | `backend/gradcam.py` | `dataset_cropped/cataract/image_100.png` | CLI Exit 0 | Generated `gradcam_output.jpg` with shape `(400, 400, 3)` using `top_conv` layer | **PASS** |
