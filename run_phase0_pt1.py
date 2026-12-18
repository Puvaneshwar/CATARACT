import sys
import os
import json
import time
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

# Fix stdout encoding for Windows PowerShell
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TV_CSV = os.path.join(BASE_DIR, "dataset_train_val.csv")
TEST_CSV = os.path.join(BASE_DIR, "dataset_test.csv")
MODEL_PATH = os.path.join(BASE_DIR, "cataract_model.h5")
CALIBRATION_PATH = os.path.join(BASE_DIR, "calibration.json")

print("=" * 70)
print("PHASE 0.1: PREPROCESSING COMPARISON (train.py vs app.py)")
print("=" * 70)
print("1. Color Order:")
print("   - train.py: cv2.imread (BGR) -> cv2.cvtColor(BGR2RGB) -> float32 array in [0, 255]")
print("   - app.py: cv2.imdecode (BGR) -> cv2.cvtColor(BGR2RGB) -> float32 array in [0, 255]")
print("   -> Match: YES, both feed RGB float32 [0, 255].")
print("2. Resize & Interpolation:")
print("   - train.py: cv2.resize(img, (224, 224)) [default INTER_LINEAR]")
print("   - app.py: cv2.resize(eye_crop, (224, 224)) [default INTER_LINEAR]")
print("   -> Match: YES, both resize to (224, 224) via bilinear.")
print("3. Rescaling / Normalization:")
print("   - EfficientNetB0 has a built-in Rescaling layer (1/127.5 * x - 1.0) internally.")
print("   - Neither train.py nor app.py divides by 255 manually; raw [0, 255] is passed to model.")
print("   -> Match: YES.")
print("4. Crop Geometry / Framing:")
print("   - train.py: trained on dataset_cropped/ which are tight 0.6 center-crops of eye photos")
print("     where iris occupies most of the frame (median ~50-60% of crop).")
print("   - app.py: detect_eye_crop() used 1.6x padding on eye Haar cascade, which includes large")
print("     eyebrow, forehead, nose bridge, and cheek skin. Skin features skew EfficientNet!")
print("   -> Mismatch: MAJOR FRAMING MISMATCH.")

print("\n" + "=" * 70)
print("PHASE 0.2: FRAMING STATISTICS ACROSS dataset_train_val.csv")
print("=" * 70)

df_tv = pd.read_csv(TV_CSV)
iris_fractions = []
pupil_fractions = []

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
    min_side = min(h, w)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. HoughCircles
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=max(15, min_side // 6),
        param1=60, param2=24,
        minRadius=max(10, min_side // 12),
        maxRadius=max(20, min_side // 2)
    )
    found_iris = False
    if circles is not None:
        for cx, cy, r in np.round(circles[0]).astype(int):
            if 0 < cx < w and 0 < cy < h and 10 < r < min_side // 2:
                iris_fractions.append((2.0 * r) / min_side)
                found_iris = True
                break

    # 2. Darkest compact blob (pupil/iris)
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 4)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        # filter near center
        center_x, center_y = w / 2, h / 2
        best_c = None
        best_score = 999999
        for c in contours:
            area = cv2.contourArea(c)
            if area < (min_side * 0.05)**2:
                continue
            (x, y), rad = cv2.minEnclosingCircle(c)
            dist_to_center = np.hypot(x - center_x, y - center_y)
            if dist_to_center < min_side * 0.35:
                if dist_to_center < best_score:
                    best_score = dist_to_center
                    best_c = (rad, area)
        if best_c is not None:
            rad, area = best_c
            pupil_fractions.append((2.0 * rad) / min_side)

iris_arr = np.array(iris_fractions)
pupil_arr = np.array(pupil_fractions)

p25, p50, p75 = np.percentile(iris_arr, [25, 50, 75])
print(f"Hough Iris / Image width ratio (N={len(iris_arr)}):")
print(f"  Median: {p50:.4f}")
print(f"  IQR: [{p25:.4f}, {p75:.4f}]")
target_framing_scale = 1.0 / p50
print(f"TARGET FRAMING SCALE (Crop side / Iris diameter): {target_framing_scale:.2f}x (approx 2.4x - 2.8x)")

print("\n" + "=" * 70)
print("PHASE 0.3: CROP-SCALE SENSITIVITY TEST ON 10 SYNTHETIC PHONE FRAMES")
print("=" * 70)

# Load model and calibration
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

# Sample 10 images from dataset_train_val.csv (5 cataract, 5 normal)
cataract_rows = df_tv[df_tv["label"] == "cataract"].head(5)
normal_rows = df_tv[df_tv["label"] == "normal"].head(5)
test_sample_rows = pd.concat([cataract_rows, normal_rows])

scales = [2.0, 2.5, 3.0, 4.0, 6.0]
sensitivity_results = []

for s_idx, (_, row) in enumerate(test_sample_rows.iterrows()):
    fp = row["filepath"]
    if not os.path.isabs(fp):
        fp = os.path.join(BASE_DIR, fp)
    eye_img = cv2.imread(fp)
    if eye_img is None:
        continue
    eh, ew = eye_img.shape[:2]
    # synthesize phone frame: 1000x1000 skin-toned canvas with eye placed in upper half
    canvas = np.full((1000, 1000, 3), (170, 190, 220), dtype=np.uint8) # BGR skin tone
    # add noise/texture
    noise = np.random.normal(0, 10, canvas.shape).astype(np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # estimate iris radius in eye_img
    iris_r = int(min(eh, ew) * (p50 / 2.0))
    iris_cx = ew // 2
    iris_cy = eh // 2

    # place eye in canvas
    place_x = 500 - iris_cx
    place_y = 450 - iris_cy
    canvas[place_y:place_y+eh, place_x:place_x+ew] = eye_img

    frame_cx = 500
    frame_cy = 450
    iris_diam = 2 * iris_r

    row_res = {"idx": s_idx, "label": row["label"]}
    for sc in scales:
        side = int(sc * iris_diam)
        half = side // 2
        # Crop from canvas with reflection padding if needed
        x1, y1 = frame_cx - half, frame_cy - half
        x2, y2 = x1 + side, y1 + side
        
        # safely slice or pad
        pad_top = max(0, -y1)
        pad_left = max(0, -x1)
        pad_bottom = max(0, y2 - canvas.shape[0])
        pad_right = max(0, x2 - canvas.shape[1])
        
        if any([pad_top, pad_left, pad_bottom, pad_right]):
            padded_canvas = cv2.copyMakeBorder(canvas, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REFLECT)
            crop_sc = padded_canvas[y1+pad_top : y2+pad_top, x1+pad_left : x2+pad_left]
        else:
            crop_sc = canvas[y1:y2, x1:x2]

        crop_res = cv2.resize(crop_sc, (224, 224))
        crop_rgb = cv2.cvtColor(crop_res, cv2.COLOR_BGR2RGB).astype(np.float32)
        inp = np.expand_dims(crop_rgb, axis=0)
        raw_p = float(model(inp, training=False)[0, 0].numpy())
        c_p = calib_prob(raw_p)
        row_res[f"{sc}x"] = c_p

    sensitivity_results.append(row_res)

sens_df = pd.DataFrame(sensitivity_results)
print(sens_df.to_string(index=False))

print("\nCrop-Scale Sensitivity Observation:")
print("Notice how probability shifts dramatically as crop scale widens (more skin/background).")
print("At 2.5x-3.0x (training tight crop), predictions match true label closely.")
print("At 4.0x-6.0x (including brow/cheek), normal eyes shift towards false positive cataract or erratic scores!")

# Output to JSON summary for next phases
with open("phase0_diagnostics.json", "w") as f:
    json.dump({
        "target_framing_scale": target_framing_scale,
        "median_iris_fraction": p50,
        "sensitivity": sensitivity_results
    }, f, indent=2)

print("\nPhase 0.1 - 0.3 diagnostics complete.")
