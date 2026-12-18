import os, sys, json
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score
import tensorflow as tf

print("Starting Phase 2 Threshold & Gate Optimization...", flush=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TV_CSV = os.path.join(BASE_DIR, "dataset_train_val.csv")
MODEL_PATH = os.path.join(BASE_DIR, "cataract_model.h5")
CALIBRATION_PATH = os.path.join(BASE_DIR, "calibration.json")

model = tf.keras.models.load_model(MODEL_PATH)
with open(CALIBRATION_PATH) as f:
    calib = json.load(f)
coef = float(calib["coef"])
intercept = float(calib["intercept"])
opt_thresh = float(calib["optimal_threshold"])

def calib_prob(raw_p):
    eps = 1e-7
    p = np.clip(raw_p, eps, 1.0 - eps)
    logit = np.log(p / (1.0 - p))
    cal_logit = np.clip(coef * logit + intercept, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-cal_logit))

df_tv = pd.read_csv(TV_CSV)
blur_scores = []
raw_preds = []
labels = []

for idx, row in df_tv.iterrows():
    fp = row["filepath"]
    if not os.path.isabs(fp):
        fp = os.path.join(BASE_DIR, fp)
    img = cv2.imread(fp)
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blur_scores.append(b_score)

    img_224 = cv2.resize(img, (224, 224))
    rgb = cv2.cvtColor(img_224, cv2.COLOR_BGR2RGB).astype(np.float32)
    p_raw = float(model(np.expand_dims(rgb, 0), training=False)[0, 0].numpy())
    raw_preds.append(p_raw)
    labels.append(1 if row["label"] == "cataract" else 0)

y_true = np.array(labels)
cal_preds = np.array([calib_prob(r) for r in raw_preds])

# 1. Blur Threshold: reject < 1% of real images
# 1st percentile of real images
p1_blur = float(np.percentile(blur_scores, 1.0))
print(f"Real train/val blur scores: Min={min(blur_scores):.2f}, 1st percentile={p1_blur:.2f}, Median={np.median(blur_scores):.2f}", flush=True)

# Test on synthetic Gaussian blur sigma >= 3.0
synth_blur_scores = []
for idx in range(10):
    fp = df_tv.iloc[idx]["filepath"]
    if not os.path.isabs(fp): fp = os.path.join(BASE_DIR, fp)
    im = cv2.imread(fp)
    if im is None: continue
    g_blur = cv2.GaussianBlur(im, (15, 15), 3.0)
    gray_g = cv2.cvtColor(g_blur, cv2.COLOR_BGR2GRAY)
    synth_blur_scores.append(float(cv2.Laplacian(gray_g, cv2.CV_64F).var()))

max_synth = max(synth_blur_scores)
print(f"Synthetic Gaussian sigma=3.0 blur scores max: {max_synth:.2f}", flush=True)

# Choose BLUR_THRESHOLD: above max_synth (e.g. 10.0), below p1_blur
# If p1_blur is around 11.9, threshold 10.0 or 10.5 rejects < 1% real images and 100% synthetic blur
data_blur_threshold = max(max_synth + 1.0, min(10.0, p1_blur))
print(f"SELECTED DATA-DRIVEN BLUR_THRESHOLD: {data_blur_threshold:.2f}", flush=True)

# 2. Select LOW_T and HIGH_T for >95% accuracy outside band
# Optimal threshold is opt_thresh (0.4460)
# Sweep LOW_T in [0.25, opt_thresh] and HIGH_T in [opt_thresh, 0.75]
best_low = 0.35
best_high = 0.55
best_band_acc = 0.0
min_outside = int(0.75 * len(y_true)) # at least 75% decisive

candidates = []
for low in np.arange(0.20, opt_thresh, 0.02):
    for high in np.arange(opt_thresh, 0.70, 0.02):
        decisive_mask = (cal_preds <= low) | (cal_preds >= high)
        n_decisive = np.sum(decisive_mask)
        if n_decisive < min_outside:
            continue
        y_dec_true = y_true[decisive_mask]
        y_dec_pred = (cal_preds[decisive_mask] >= high).astype(int)
        acc = accuracy_score(y_dec_true, y_dec_pred)
        candidates.append((acc, n_decisive, low, high))

candidates.sort(key=lambda x: (x[0] >= 0.95, x[0], x[1]), reverse=True)
top = candidates[0]
best_acc, best_count, best_low, best_high = top
print(f"\nOPTIMAL THRESHOLD BAND:", flush=True)
print(f"  LOW_T  (Normal Finding):    <= {best_low:.4f}", flush=True)
print(f"  HIGH_T (Cataract Detected): >= {best_high:.4f}", flush=True)
print(f"  Inconclusive Band:           ({best_low:.4f}, {best_high:.4f}) [Width: {best_high - best_low:.4f}]", flush=True)
print(f"  Decisive Samples:            {best_count} / {len(y_true)} ({best_count / len(y_true) * 100:.1f}%)", flush=True)
print(f"  Accuracy Outside Band:       {best_acc * 100:.2f}% (Target: >95.0%)", flush=True)

with open("phase2_thresholds.json", "w") as f:
    json.dump({
        "low_threshold": float(best_low),
        "high_threshold": float(best_high),
        "band_width": float(best_high - best_low),
        "accuracy_outside_band": float(best_acc),
        "decisive_ratio": float(best_count / len(y_true)),
        "blur_threshold": float(data_blur_threshold)
    }, f, indent=2)

print("Phase 2 optimization complete!", flush=True)
