import os, cv2, numpy as np, pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TV_CSV = os.path.join(BASE_DIR, "dataset_train_val.csv")
df_tv = pd.read_csv(TV_CSV)

def find_iris_precise(gray):
    h, w = gray.shape[:2]
    min_dim = min(h, w)
    
    # 1. Multi-radius Hough
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=max(10, min_dim // 5),
        param1=60, param2=20,
        minRadius=max(6, int(min_dim * 0.12)),
        maxRadius=max(12, int(min_dim * 0.48))
    )
    best_c = None
    best_score = -999.0
    center_ref = (w / 2.0, h / 2.0)

    if circles is not None:
        for cx, cy, r in np.round(circles[0]).astype(int):
            if r <= 0 or cx - r < 0 or cy - r < 0 or cx + r >= w or cy + r >= h:
                continue
            patch = gray[cy - r : cy + r + 1, cx - r : cx + r + 1]
            ph, pw = patch.shape
            py, px = np.ogrid[:ph, :pw]
            d2 = (px - r)**2 + (py - r)**2
            inner = d2 <= (r * 0.45)**2
            ring = (d2 <= r**2) & ~inner
            if inner.any() and ring.any():
                contrast = float(patch[ring].mean()) - float(patch[inner].mean())
                dist = np.hypot(cx - center_ref[0], cy - center_ref[1]) / min_dim
                score = contrast - (dist * 12.0)
                if score > best_score and contrast >= 4.0:
                    best_score = score
                    best_c = (cx, cy, r)

    if best_c is not None:
        return best_c[0], best_c[1], best_c[2], True

    # 2. Minimum intensity blob near center (pupil locator)
    # The pupil is the absolute darkest circular structure in the eye ROI
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    # Search within center 70% of ROI
    c_y1, c_y2 = int(h * 0.15), int(h * 0.85)
    c_x1, c_x2 = int(w * 0.15), int(w * 0.85)
    center_roi = blurred[c_y1:c_y2, c_x1:c_x2]
    
    # Find minimum intensity coordinate
    min_val, _, min_loc, _ = cv2.minMaxLoc(center_roi)
    pupil_x = c_x1 + min_loc[0]
    pupil_y = c_y1 + min_loc[1]

    # Grow threshold around min_val
    thresh_val = min(120, min_val + 28)
    _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY_INV)
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    best_rad = int(min_dim * 0.28)
    for c in cnts:
        if cv2.pointPolygonTest(c, (float(pupil_x), float(pupil_y)), False) >= 0:
            (x, y), rad = cv2.minEnclosingCircle(c)
            pupil_x, pupil_y = int(x), int(y)
            best_rad = max(int(min_dim * 0.22), min(int(min_dim * 0.45), int(rad * 2.4)))
            return pupil_x, pupil_y, best_rad, True

    return pupil_x, pupil_y, best_rad, True

# Test precision on 30 train/val images
correct = 0
total = 0
for i in range(30):
    row = df_tv.iloc[i]
    fp = row["filepath"]
    if not os.path.isabs(fp): fp = os.path.join(BASE_DIR, fp)
    im = cv2.imread(fp)
    if im is None: continue
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    cx, cy, r, ok = find_iris_precise(g)
    # Training images are already centered on the eye
    # So cx, cy should be within 15% of image center (w/2, h/2)
    err = np.hypot(cx - im.shape[1]/2, cy - im.shape[0]/2) / min(im.shape[:2])
    total += 1
    if err <= 0.15:
        correct += 1

print(f"Precise Iris Locator Centering: {correct} / {total} ({correct/total*100:.1f}%)")
