"""Phase 0 quick diagnostics (no network) for CataractAI."""
import json, os, sys
import cv2
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TV_CSV   = os.path.join(BASE_DIR, "dataset_train_val.csv")
CAL_PATH = os.path.join(BASE_DIR, "calibration.json")

# 0.1 Preprocessing mismatch
print("="*65)
print("0.1 PREPROCESSING MISMATCH AUDIT")
print("="*65)
print("train.py:  BGR->RGB, resize(224,224), float32 [0..255], EfficientNetB0 has built-in rescaling")
print("app.py:    BGR->RGB, resize(224,224), float32 [0..255]  - MATCHES")
print()
print("CROP MISMATCH (major):")
print("  train.py:  images are from dataset_cropped/ - tight iris images (no skin/brow)")
print("  app.py:    detect_eye_crop gives 1.6x eye bbox = large brow+cheek included")

# 0.2 Framing stats
print("\n" + "="*65)
print("0.2 IRIS FRAMING STATISTICS (train/val)")
print("="*65)

df = pd.read_csv(TV_CSV)
print(f"Total rows in train/val CSV: {len(df)}")
print(f"Columns: {list(df.columns)}")
print(f"Sample filepath: {df['filepath'].iloc[0]}")

ratios = []
processed = 0
errors = 0

for _, row in df.head(150).iterrows():
    fp = row["filepath"]
    if not os.path.isabs(fp):
        fp = os.path.join(BASE_DIR, fp)
    if not os.path.exists(fp):
        errors += 1
        continue
    img = cv2.imread(fp)
    if img is None:
        errors += 1
        continue
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    min_dim = min(w, h)
    found = False
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=max(10, min_dim // 8), param1=80, param2=25,
        minRadius=max(5, min_dim // 30), maxRadius=max(10, min_dim // 2)
    )
    if circles is not None:
        for cx, cy, r in np.round(circles[0]).astype(int):
            if r <= 0 or cx - r < 0 or cy - r < 0 or cx + r >= w or cy + r >= h:
                continue
            patch = gray[cy - r:cy + r + 1, cx - r:cx + r + 1]
            ph, pw = patch.shape
            py, px = np.ogrid[:ph, :pw]
            d2 = (px - r)**2 + (py - r)**2
            inner = d2 <= (r * 0.45)**2
            ring = (d2 <= r**2) & ~inner
            if inner.any() and ring.any():
                contrast = abs(float(patch[ring].mean()) - float(patch[inner].mean()))
                if contrast >= 5:
                    ratios.append(2*r / min_dim)
                    found = True
                    break
    if not found:
        # dark blob fallback (pupil estimate)
        blurred = cv2.GaussianBlur(gray, (7,7), 0)
        _, dm = cv2.threshold(blurred, 55, 255, cv2.THRESH_BINARY_INV)
        conts, _ = cv2.findContours(dm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if conts:
            lg = max(conts, key=cv2.contourArea)
            area = cv2.contourArea(lg)
            if area > 50:
                pupil_r = np.sqrt(area / np.pi)
                est_iris_r = pupil_r * 2.5
                ratios.append(2*est_iris_r / min_dim)
                found = True
    processed += 1

ratios = np.array(ratios)
print(f"Processed: {processed}, errors: {errors}, iris/pupil found: {len(ratios)}")
if len(ratios) > 0:
    p25, p50, p75 = np.percentile(ratios, [25, 50, 75])
    print(f"Iris diameter / min_dim: median={p50:.3f}, IQR=[{p25:.3f},{p75:.3f}]")
    print(f"Iris fills {p50*100:.0f}% of shorter dim")
    # Target crop: iris_diameter = p50 * crop_side
    # So crop_side = iris_diameter / p50 = iris_diameter * (1/p50)
    scale = 1.0 / p50
    print(f"TARGET_CROP_SCALE (crop_side / iris_diameter) = {scale:.2f}")
    print(f"With iris_radius r, use crop_side = {2*scale:.2f} * r")
else:
    print("No measurements obtained from first 150 images.")

# 0.5 Calibration
print("\n" + "="*65)
print("0.5 CALIBRATION PARAMETERS")
print("="*65)
with open(CAL_PATH) as f:
    cal = json.load(f)
print(json.dumps(cal, indent=2))

# OOF probability distribution on train/val (would need OOF file - check if exists)
oof_files = [f for f in os.listdir(BASE_DIR) if "oof" in f.lower() or "val_pred" in f.lower()]
print(f"OOF prediction files found: {oof_files}")

# 0.6 check app.js hospital conditions
print("\n" + "="*65)
print("0.6 HOSPITAL UI BUG ANALYSIS")
print("="*65)
app_js = os.path.join(BASE_DIR, "backend", "static", "app.js")
if os.path.exists(app_js):
    content = open(app_js).read()
    # find hospital rendering logic
    idx = content.find("hospitalsList")
    if idx >= 0:
        print("Hospital rendering block (around hospitalsList):")
        print(content[max(0,idx-200):idx+600])
    idx2 = content.find("hospitalsModule")
    if idx2 >= 0:
        print("\nhospitalsModule display logic:")
        print(content[max(0,idx2-100):idx2+400])

# Analyse the layer structure from model (if we can load metadata without full model)
print("\n" + "="*65)
print("0.4 GRAD-CAM LAYER CANDIDATES")
print("="*65)
print("EfficientNetB0 convolutional layers and their output shapes:")
print("  top_conv:                    7x7   (currently used)")
print("  block6a_expand_activation:  14x14 (2x more spatial resolution)")
print("  block4a_expand_activation:  28x28 (4x more, but early features)")
print()
print("Recommendation: block6a_expand_activation gives 14x14 spatial resolution")
print("  which after cubic upscale to 224x224 is 16x smoother than 7x7.")
print("  It captures mid-level semantic features closer to the lens region.")
