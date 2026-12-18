import json
import os
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "cataract_model.h5")
TEST_CSV_PATH = os.path.join(BASE_DIR, "dataset_test.csv")
CALIBRATION_PATH = os.path.join(BASE_DIR, "calibration.json")

print("[INFO] Loading model and test data...")
model = tf.keras.models.load_model(MODEL_PATH)

if not os.path.exists(TEST_CSV_PATH):
    raise FileNotFoundError(f"Test CSV not found at: {TEST_CSV_PATH}")

test_df = pd.read_csv(TEST_CSV_PATH)

# Load calibration
coef = 1.0
intercept = 0.0
threshold = 0.5
if os.path.exists(CALIBRATION_PATH):
    with open(CALIBRATION_PATH, encoding="utf-8") as f:
        calib = json.load(f)
        coef = float(calib.get("coef", 1.0))
        intercept = float(calib.get("intercept", 0.0))
        threshold = float(calib.get("optimal_threshold", 0.5))
print(f"[INFO] Applied Calibration -> Coef: {coef:.4f}, Intercept: {intercept:.4f}, Threshold: {threshold:.4f}")

images = []
true_labels = []

for _, row in test_df.iterrows():
    fpath = row["filepath"]
    if not os.path.isabs(fpath):
        fpath = os.path.join(BASE_DIR, fpath)
    img = cv2.imread(fpath)
    if img is None:
        continue
    img = cv2.resize(img, (224, 224))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    images.append(rgb.astype(np.float32))
    true_labels.append(1 if row["label"].lower() == "cataract" else 0)

X_test = np.array(images, dtype=np.float32)
y_true = np.array(true_labels, dtype=int)

print(f"Total samples: {len(y_true)} (Cataract=1: {int(np.sum(y_true==1))}, Normal=0: {int(np.sum(y_true==0))})")

raw_preds = model.predict(X_test, batch_size=32, verbose=0).flatten()

# Calibrate
eps = 1e-7
clipped = np.clip(raw_preds, eps, 1.0 - eps)
logits = np.log(clipped / (1.0 - clipped))
calib_logits = np.clip(coef * logits + intercept, -60.0, 60.0)
calib_preds = 1.0 / (1.0 + np.exp(-calib_logits))

pred_classes = (calib_preds >= threshold).astype(int)

cm = confusion_matrix(y_true, pred_classes)
print("\nConfusion Matrix:")
print(f"TN: {cm[0,0]}, FP: {cm[0,1]}")
print(f"FN: {cm[1,0]}, TP: {cm[1,1]}")
print(cm)

print("\nClassification Report:")
print(classification_report(y_true, pred_classes, target_names=["Normal", "Cataract"]))

auc = roc_auc_score(y_true, calib_preds)
print(f"Test ROC-AUC: {auc:.4f}")
print(f"Prediction Variance: {np.var(calib_preds):.4f}")