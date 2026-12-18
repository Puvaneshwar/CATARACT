import os
import cv2
import numpy as np
import pandas as pd
from backend.app import detect_eye_crop, _locate_iris_in_roi

art_dir = r"C:\Users\DINESHKUMAR\.gemini\antigravity\brain\efac09b1-3b52-473d-b8c0-9c12593b475d"
os.makedirs(art_dir, exist_ok=True)

df = pd.read_csv("dataset_train_val.csv")

# --- 1. Draw detected iris circle on 12 training images ---
sample_12 = df.iloc[np.linspace(0, len(df)-1, 12, dtype=int)].reset_index(drop=True)
panels_12 = []

for idx, row in sample_12.iterrows():
    img = cv2.imread(row["filepath"])
    h, w = img.shape[:2]
    vis = img.copy()
    gray = cv2.cvtColor(vis, cv2.COLOR_BGR2GRAY)
    ix, iy, ir, is_iris = _locate_iris_in_roi(gray)
    min_dim = min(h, w)
    ratio = (2.0 * ir) / min_dim
    # Draw green circle for iris
    cv2.circle(vis, (ix, iy), ir, (0, 255, 0), 2)
    cv2.circle(vis, (ix, iy), 3, (0, 0, 255), -1)
    lbl = row["label"]
    txt = f"{lbl} r={ir} d/w={ratio:.2f}"
    cv2.putText(vis, txt, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    vis = cv2.resize(vis, (200, 200))
    panels_12.append(vis)

row1 = np.hstack(panels_12[0:4])
row2 = np.hstack(panels_12[4:8])
row3 = np.hstack(panels_12[8:12])
sheet_12 = np.vstack([row1, row2, row3])
sheet_12_path = os.path.join(art_dir, "iris_detection_12.jpg")
cv2.imwrite(sheet_12_path, sheet_12)
print("Saved iris_detection_12.jpg:", sheet_12_path)

# --- 2. Crop 30 images (20 real, 10 phone-style synthetic) ---
panels_30 = []
centered_count = 0
total_crops = 30

# 20 real images
real_20 = df.iloc[np.linspace(0, len(df)-1, 20, dtype=int)].reset_index(drop=True)
for idx, row in real_20.iterrows():
    img = cv2.imread(row["filepath"])
    crop, bbox, method = detect_eye_crop(img)
    if crop is None:
        crop = cv2.resize(img, (224, 224))
        is_centered = False
    else:
        ch, cw = crop.shape[:2]
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        cix, ciy, cir, _ = _locate_iris_in_roi(gray_crop)
        center_dx = abs(cix - cw/2) / cw
        center_dy = abs(ciy - ch/2) / ch
        is_centered = (center_dx <= 0.10 and center_dy <= 0.10)
    
    if is_centered:
        centered_count += 1
    
    vis_c = cv2.resize(crop, (150, 150))
    cv2.circle(vis_c, (75, 75), 3, (0, 255, 0), -1)
    cv2.putText(vis_c, f"Real #{idx+1} {'OK' if is_centered else 'DEV'}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0) if is_centered else (0, 0, 255), 1)
    panels_30.append(vis_c)

# 10 synthetic phone-style images
synth_10 = df.iloc[np.linspace(10, len(df)-10, 10, dtype=int)].reset_index(drop=True)
for idx, row in synth_10.iterrows():
    img = cv2.imread(row["filepath"])
    h, w = img.shape[:2]
    canvas = np.full((1000, 1000, 3), (170, 185, 210), dtype=np.uint8)
    noise = np.random.normal(0, 8, canvas.shape).astype(np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cx, cy = 500, 500
    canvas[cy - h//2 : cy - h//2 + h, cx - w//2 : cx - w//2 + w] = img
    
    crop, bbox, method = detect_eye_crop(canvas)
    if crop is None:
        crop = cv2.resize(canvas, (224, 224))
        is_centered = False
    else:
        ch, cw = crop.shape[:2]
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        cix, ciy, cir, _ = _locate_iris_in_roi(gray_crop)
        center_dx = abs(cix - cw/2) / cw
        center_dy = abs(ciy - ch/2) / ch
        is_centered = (center_dx <= 0.10 and center_dy <= 0.10)

    if is_centered:
        centered_count += 1
    
    vis_c = cv2.resize(crop, (150, 150))
    cv2.circle(vis_c, (75, 75), 3, (0, 255, 0), -1)
    cv2.putText(vis_c, f"Synth #{idx+1} {'OK' if is_centered else 'DEV'}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0) if is_centered else (0, 0, 255), 1)
    panels_30.append(vis_c)

rows = [np.hstack(panels_30[i*6:(i+1)*6]) for i in range(5)]
sheet_30 = np.vstack(rows)
sheet_30_path = os.path.join(art_dir, "contact_sheet_30_crops.jpg")
cv2.imwrite(sheet_30_path, sheet_30)
print("Saved contact_sheet_30_crops.jpg:", sheet_30_path)
print(f"Iris centered within 10%: {centered_count}/{total_crops} ({centered_count/total_crops*100:.1f}%)")
