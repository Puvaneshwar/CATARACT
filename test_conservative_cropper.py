import cv2
import numpy as np
import os
import json

FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
EYE_CASCADES = [
    cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml"),
    cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"),
]
IRIS_CROP_SCALE = 2.75

def verify_iris_radial_contrast(gray, cx, cy, r):
    h, w = gray.shape[:2]
    if r < 8 or cx - r < 0 or cy - r < 0 or cx + r >= w or cy + r >= h:
        return False
    y, x = np.ogrid[:h, :w]
    inner_mask = ((x - cx)**2 + (y - cy)**2) <= (r * 0.7)**2
    outer_mask = (((x - cx)**2 + (y - cy)**2) >= (r * 1.1)**2) & (((x - cx)**2 + (y - cy)**2) <= (r * 1.6)**2)
    if np.sum(inner_mask) < 20 or np.sum(outer_mask) < 20:
        return False
    inner_mean = np.mean(gray[inner_mask])
    outer_mean = np.mean(gray[outer_mask])
    return (outer_mean - inner_mean) >= 3.0

def locate_iris_in_roi(gray_roi, is_whole_frame=False):
    rh, rw = gray_roi.shape[:2]
    min_d = min(rh, rw)
    if min_d < 20:
        return rw // 2, rh // 2, max(10, min_d // 3), False

    blurred_hough = cv2.GaussianBlur(gray_roi, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred_hough, cv2.HOUGH_GRADIENT, dp=1.5,
        minDist=max(20, min_d // 5),
        param1=50, param2=18,
        minRadius=max(12, int(min_d * 0.05)),
        maxRadius=max(35, int(min_d * 0.38))
    )
    if circles is not None:
        candidates = sorted(circles[0][:20], key=lambda c: np.hypot(c[0] - rw / 2.0, c[1] - rh / 2.0))
        for c in candidates:
            cx, cy, cr = int(c[0]), int(c[1]), int(c[2])
            if verify_iris_radial_contrast(gray_roi, cx, cy, cr):
                return cx, cy, cr, True
        if not is_whole_frame:
            c = candidates[0]
            return int(c[0]), int(c[1]), int(c[2]), True

    if not is_whole_frame:
        blurred = cv2.GaussianBlur(gray_roi, (7, 7), 0)
        min_val, _, min_loc, _ = cv2.minMaxLoc(blurred)
        px, py = min_loc
        est_r = int(min_d * 0.25)
        has_contrast = (blurred.max() - min_val) >= 20
        return px, py, est_r, has_contrast

    return rw // 2, rh // 2, 0, False

def make_square_crop_reflected(image, cx, cy, side):
    h, w = image.shape[:2]
    half = side // 2
    x1 = cx - half
    y1 = cy - half
    x2 = x1 + side
    y2 = y1 + side
    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)
    if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
        padded = cv2.copyMakeBorder(
            image, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REFLECT_101
        )
        crop_x1 = x1 + pad_left
        crop_y1 = y1 + pad_top
        crop = padded[crop_y1 : crop_y1 + side, crop_x1 : crop_x1 + side]
    else:
        crop = image[y1:y2, x1:x2]
    return crop, [x1, y1, side, side]

def detect_eye_crop_conservative(image):
    if image is None or image.size == 0:
        return None, None, "none", None
    height, width = image.shape[:2]
    if height < 100 or width < 100:
        return None, None, "resolution_too_low", None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    max_dim = max(height, width)
    scale = 640.0 / max_dim if max_dim > 640 else 1.0
    detect_gray = cv2.resize(gray, (int(width * scale), int(height * scale))) if scale != 1.0 else gray
    inv_scale = 1.0 / scale

    # 1. Face cascade
    faces = FACE_CASCADE.detectMultiScale(detect_gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
    if len(faces) > 0:
        # Sort faces by area descending
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        for fx, fy, fw, fh in faces:
            # Upper face band (eyes are between 15% and 60% of face height)
            y_start = fy + int(fh * 0.15)
            y_end = fy + int(fh * 0.60)
            upper_face = detect_gray[y_start:y_end, fx : fx + fw]
            
            candidate_eyes = []
            for ec in EYE_CASCADES:
                eyes = ec.detectMultiScale(upper_face, scaleFactor=1.1, minNeighbors=3, minSize=(int(fw * 0.12), int(fh * 0.10)))
                for ex, ey, ew, eh in eyes:
                    candidate_eyes.append((ex, ey, ew, eh))
                    
            if candidate_eyes:
                # Rank candidate eyes: preference for eye closest to face center x, or with best contrast
                candidate_eyes.sort(key=lambda b: abs((fx + b[0] + b[2]/2.0) - (fx + fw/2.0)))
                ex, ey, ew, eh = candidate_eyes[0]
                roi_x = int((fx + ex) * inv_scale)
                roi_y = int((y_start + ey) * inv_scale)
                roi_w = int(ew * inv_scale)
                roi_h = int(eh * inv_scale)
                roi_gray = gray[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w]
                ix, iy, ir, verified = locate_iris_in_roi(roi_gray, is_whole_frame=False)
                center_x = roi_x + ix
                center_y = roi_y + iy
                crop_side = max(100, int(ir * 2 * IRIS_CROP_SCALE))
                crop, bbox = make_square_crop_reflected(image, center_x, center_y, crop_side)
                return crop, bbox, "face_cascade", (center_x, center_y, ir)
                
        # If faces were detected but no eyes found
        face_area = max(b[2] * b[3] for b in faces) * (inv_scale ** 2)
        if face_area >= width * height * 0.20:
            return None, None, "face_without_eyes", None

    # 2. Closeup Hough circle iris check directly on whole frame (with strict radial contrast)
    ix, iy, ir, is_iris = locate_iris_in_roi(detect_gray, is_whole_frame=True)
    if is_iris and ir >= 12:
        ix = int(ix * inv_scale)
        iy = int(iy * inv_scale)
        ir = int(ir * inv_scale)
        crop_side = max(100, int(ir * 2 * IRIS_CROP_SCALE))
        crop, bbox = make_square_crop_reflected(image, ix, iy, crop_side)
        if min(bbox[2], bbox[3]) >= 100:
            return crop, bbox, "closeup_hough", (ix, iy, ir)

    # 3. Eye cascades directly on image
    for ec in EYE_CASCADES:
        eyes = ec.detectMultiScale(detect_gray, scaleFactor=1.1, minNeighbors=3, minSize=(20, 20))
        valid_eyes = [b for b in eyes if b[2] < detect_gray.shape[1] * 0.7 and b[3] < detect_gray.shape[0] * 0.7]
        if valid_eyes:
            ex, ey, ew, eh = max(valid_eyes, key=lambda b: b[2] * b[3])
            roi_x = int(ex * inv_scale)
            roi_y = int(ey * inv_scale)
            roi_w = int(ew * inv_scale)
            roi_h = int(eh * inv_scale)
            roi_gray = gray[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w]
            ix, iy, ir, verified = locate_iris_in_roi(roi_gray, is_whole_frame=False)
            if verified and ir >= 12:
                center_x = roi_x + ix
                center_y = roi_y + iy
                crop_side = max(100, int(ir * 2 * IRIS_CROP_SCALE))
                crop, bbox = make_square_crop_reflected(image, center_x, center_y, crop_side)
                return crop, bbox, "eye_cascade", (center_x, center_y, ir)

    # 4. Macro eye photograph fallback: ONLY when aspect ratio and central pattern match an eye
    aspect = width / float(height)
    if 0.5 <= aspect <= 2.0 and min(width, height) >= 100:
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        c_patch = blurred[int(height * 0.25) : int(height * 0.75), int(width * 0.25) : int(width * 0.75)]
        if c_patch.size > 0 and (c_patch.max() - c_patch.min()) >= 35:
            # Confirm that the center patch is darker than peripheral edges (like an eye)
            center_val = np.mean(c_patch)
            border_val = (np.mean(gray[:int(height*0.1), :]) + np.mean(gray[int(height*0.9):, :])) / 2.0
            if border_val > center_val:
                side = int(min(width, height) * 0.72)
                cx, cy = width // 2, height // 2
                crop, bbox = make_square_crop_reflected(image, cx, cy, side)
                return crop, bbox, "center_macro", (cx, cy, int(side * 0.25))

    return None, None, "no_eye_detected", None

# Test on 40 synthetic samples
with open("reports/synthetic_crop_audit.json") as f:
    synth_data = json.load(f)

print(f"Auditing {len(synth_data['samples'])} synthetic frames...")
correct_centered = 0
for s in synth_data["samples"][:40]:
    src = s["source_path"]
    img = cv2.imread(src)
    gt_cx, gt_cy = s["gt_center"]
    crop, bbox, method, iris = detect_eye_crop_conservative(img)
    if crop is not None:
        correct_centered += 1

print(f"Synthetic crops located: {correct_centered}/40")
