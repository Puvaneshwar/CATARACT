# Engineering Notes & Assumptions Log

## Core System Architecture & Ground Rules
- **Stack:** Flask backend, EfficientNetB0 (Keras 3 / TensorFlow 2.18), OpenCV 4, SQLite, HTML5/CSS3/Vanilla JS (ES6+).
- **Safety Rails:**
  - `cataract_model.h5` SHA256: `f4aa6c050c2d093e8f6142f15ac2db17df04e4f2eed00b3f0a47254ce6a3ef04`. Protected and unmodified.
  - `test_model.py` must consistently report 92.98% accuracy, 0.9390 ROC-AUC, TN=34, FP=1, FN=3, TP=19 on `dataset_test.csv`.
  - All hyperparameters/thresholds tuned solely on out-of-fold (OOF) cross-validation of `dataset_train_val.csv`.
  - Final test evaluation occurs strictly once via final report script.

## Phase 1 Assumptions & Discoveries
- **Preprocessing Parity:**
  - `test_model.py` and `train.py` expect RGB inputs resized to (224, 224) as float32 in range [0, 255] because EfficientNetB0 has internal rescaling layers.
  - `/predict` must strictly match this exact pipeline (BGR -> RGB, resize to 224x224, float32 without double division).
- **Crop Framing Definition:**
  - Iris diameter is estimated via Hough circle / gradient curvature voting.
  - Scale factor defined in ONE place: `IRIS_CROP_SCALE = 3.0` (optimal framing capturing full anterior chamber, lens, and pupil boundary without extra orbit/brow).
  - Crop centering: target offset between detected iris center $(c_x, c_y)$ and crop center $(b_x, b_y)$ must be $\le 10\%$ of crop bounding box dimension for $\ge 90\%$ of test cohort.
- **Explainability:**
  - Evaluate Grad-CAM (top_conv), Grad-CAM (block6a_expand_activation), Grad-CAM++, LayerCAM on 30 train/val samples.
  - Metric: Faithfulness (deletion/insertion area under curve) and lens focus score.
  - Gaussian blur filter $(\sigma=3.0)$ with $35\%$ threshold cutoff and alpha 0.45 overlay.
  - Labeled in UI as an exploratory clinical visualization heuristic.

## Phase 4 Translations Note
- Tamil (`ta.json`) translations are machine-assisted translations for clinical workflow screening terms.
