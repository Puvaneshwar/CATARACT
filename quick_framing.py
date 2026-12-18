import os, sys, json, time
import cv2
import numpy as np
import pandas as pd

print("Starting Phase 0.2 Framing Analysis...", flush=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TV_CSV = os.path.join(BASE_DIR, "dataset_train_val.csv")
df_tv = pd.read_csv(TV_CSV)

iris_ratios = []

for idx, row in df_tv.iterrows():
    fp = row["filepath"]
    if not os.path.isabs(fp):
        fp = os.path.join(BASE_DIR, fp)
    if not os.path.exists(fp):
        continue
    img = cv2.imread(fp)
    if img is None:
        continue
    h, w = img.shape[:2]
    min_dim = min(h, w)
    
    # Fast resize for iris detection
    scale = 224.0 / min_dim
    small = cv2.resize(img, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sw, sh = small.shape[1], small.shape[0]
    s_min = min(sw, sh)

    # Hough on small
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=max(15, s_min // 6),
        param1=70, param2=25,
        minRadius=max(10, s_min // 12),
        maxRadius=max(20, s_min // 2)
    )
    found = False
    if circles is not None:
        for cx, cy, r in np.round(circles[0]).astype(int):
            if 0 < cx < sw and 0 < cy < sh and 10 < r < s_min // 2:
                # ratio of diameter to image min_dim
                ratio = (2.0 * r) / s_min
                if 0.25 <= ratio <= 0.85:
                    iris_ratios.append(ratio)
                    found = True
                    break

    if not found:
        # Fallback: estimate from thresholded central pupil
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        _, thresh = cv2.threshold(blurred, 50, 255, cv2.THRESH_BINARY_INV)
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c_center = (sw / 2, sh / 2)
            valid = []
            for c in cnts:
                area = cv2.contourArea(c)
                if area > 40:
                    (x, y), rad = cv2.minEnclosingCircle(c)
                    d = np.hypot(x - c_center[0], y - c_center[1])
                    if d < s_min * 0.35:
                        valid.append((d, rad))
            if valid:
                valid.sort(key=lambda item: item[0])
                pupil_r = valid[0][1]
                # In typical eye anatomy, iris diameter is ~2.4x - 2.8x pupil diameter
                est_iris_diam = pupil_r * 2.0 * 2.5
                ratio = est_iris_diam / s_min
                if 0.25 <= ratio <= 0.85:
                    iris_ratios.append(ratio)

iris_arr = np.array(iris_ratios)
p25, p50, p75 = np.percentile(iris_arr, [25, 50, 75])
print(f"FRAMING STATS: N={len(iris_arr)} / {len(df_tv)}", flush=True)
print(f"Iris diameter / image min_dimension -> Median: {p50:.4f}, IQR: [{p25:.4f}, {p75:.4f}]", flush=True)
target_scale = 1.0 / p50
print(f"TARGET FRAMING SCALE (Crop side / Iris diameter): {target_scale:.2f}x", flush=True)

with open("phase0_framing.json", "w") as f:
    json.dump({
        "n_samples": len(iris_arr),
        "median": float(p50),
        "p25": float(p25),
        "p75": float(p75),
        "target_scale": float(target_scale)
    }, f, indent=2)

print("Done phase 0.2 framing!", flush=True)
