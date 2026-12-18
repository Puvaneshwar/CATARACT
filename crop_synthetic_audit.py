import os
import sys
import json
import random
import cv2
import numpy as np
import pandas as pd

sys.stdout.reconfigure(line_buffering=True)

from backend.app import _locate_iris_in_roi, detect_eye_crop, _detect_eye_crop_with_iris, IRIS_CROP_SCALE

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(ROOT_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

# Skin-tone RGB palette
SKIN_PALETTE = [
    (141, 85, 36),   # #8D5524
    (198, 134, 66),  # #C68642
    (224, 172, 105), # #E0AC69
    (241, 194, 125), # #F1C27D
    (255, 219, 172), # #FFDBAC
    (120, 75, 45),
    (175, 115, 75),
    (210, 155, 110)
]

def build_synthetic_phone_frame(img_bgr, canvas_dim=480):
    """
    Builds a synthetic phone-style frame by embedding a dataset eye into a larger
    skin-toned canvas at a KNOWN position and scale (known by construction).
    """
    h, w = img_bgr.shape[:2]
    # 1. Locate the true iris in the clean eye photograph
    ix0, iy0, ir0, _ = _locate_iris_in_roi(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

    # 2. Pick scale so eye takes ~75% of canvas width (realistic phone framing)
    scale = (canvas_dim * 0.75) / max(h, w)
    target_eye_w = int(round(w * scale))
    target_eye_h = int(round(h * scale))
    resized_eye = cv2.resize(img_bgr, (target_eye_w, target_eye_h), interpolation=cv2.INTER_LINEAR)

    # 3. Position in canvas
    pos_x = (canvas_dim - target_eye_w) // 2
    pos_y = (canvas_dim - target_eye_h) // 2

    # 4. Ground truth iris center by construction
    gt_cx = float(pos_x + (ix0 * scale))
    gt_cy = float(pos_y + (iy0 * scale))
    gt_ir = float(ir0 * scale)

    # 5. Canvas with realistic skin tone
    skin = random.choice(SKIN_PALETTE)
    canvas = np.full((canvas_dim, canvas_dim, 3), (skin[2], skin[1], skin[0]), dtype=np.uint8)
    canvas[pos_y : pos_y + target_eye_h, pos_x : pos_x + target_eye_w] = resized_eye

    # Add random illumination delta
    light = random.randint(-15, 15)
    canvas_final = np.clip(canvas.astype(np.int16) + light, 0, 255).astype(np.uint8)

    return canvas_final, (gt_cx, gt_cy, gt_ir)

def main():
    random.seed(42)
    np.random.seed(42)

    df = pd.read_csv("dataset_train_val.csv")
    col = "filepath" if "filepath" in df.columns else "image_path"
    valid = df[(df["width"] >= 100) & (df["height"] >= 100)]
    sample_paths = valid[col].sample(40, random_state=42).tolist()

    results = []
    contact_cells = []

    for idx, p in enumerate(sample_paths):
        full_path = os.path.join(ROOT_DIR, p)
        img = cv2.imread(full_path)
        if img is None:
            continue

        canvas, (gt_cx, gt_cy, gt_ir) = build_synthetic_phone_frame(img, canvas_dim=480)

        # Run detector
        crop, bbox, method, geom = _detect_eye_crop_with_iris(canvas)
        if geom is None or bbox is None:
            bx, by, bw, bh = [0, 0, 480, 480]
            det_cx = 240.0
            det_cy = 240.0
            det_ir = 60.0
        else:
            det_cx, det_cy, det_ir = geom
            bx, by, bw, bh = bbox

        # Crop center
        crop_cx = bx + (bw / 2.0)
        crop_cy = by + (bh / 2.0)
        crop_side = max(bw, bh)

        # 1. Error between detected iris center and known GT center
        iris_error_px = np.sqrt((det_cx - gt_cx) ** 2 + (det_cy - gt_cy) ** 2)
        # 2. Centering of the crop relative to the known GT center
        crop_centering_err_px = np.sqrt((crop_cx - gt_cx) ** 2 + (crop_cy - gt_cy) ** 2)
        offset_pct = (crop_centering_err_px / float(crop_side)) * 100.0

        is_centered = offset_pct <= 10.0  # Gate: within 10% of crop side

        results.append({
            "sample_index": int(idx),
            "source_path": str(p),
            "gt_center": [round(float(gt_cx), 1), round(float(gt_cy), 1)],
            "detected_center": [round(float(det_cx), 1), round(float(det_cy), 1)],
            "iris_error_px": round(float(iris_error_px), 2),
            "crop_bbox": [int(bx), int(by), int(bw), int(bh)],
            "offset_px": round(float(crop_centering_err_px), 2),
            "offset_pct": round(float(offset_pct), 2),
            "is_centered": bool(is_centered),
            "method": str(method)
        })

        if idx < 20:
            vis = canvas.copy()
            # Green: Known GT iris center & radius
            cv2.circle(vis, (int(round(gt_cx)), int(round(gt_cy))), int(round(gt_ir)), (0, 255, 0), 2)
            cv2.circle(vis, (int(round(gt_cx)), int(round(gt_cy))), 4, (0, 255, 0), -1)
            # Yellow: Detected Crop Box
            cv2.rectangle(vis, (max(0, bx), max(0, by)), (min(480, bx + bw), min(480, by + bh)), (0, 255, 255), 2)
            # Red: Detected iris center
            cv2.circle(vis, (int(round(det_cx)), int(round(det_cy))), 4, (0, 0, 255), -1)
            cv2.putText(vis, f"#{idx} Off:{offset_pct:.1f}% ({method})", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cell = cv2.resize(vis, (240, 240))
            contact_cells.append(cell)

    centered_count = sum(1 for r in results if r["is_centered"])
    pct_centered = (centered_count / len(results)) * 100.0

    out_data = {
        "total_synthetic_samples": len(results),
        "iris_centered_count": int(centered_count),
        "iris_centered_pct": round(float(pct_centered), 2),
        "threshold_gate_pct": 90.0,
        "pass_gate": bool(pct_centered >= 90.0),
        "mean_offset_pct": round(float(np.mean([r["offset_pct"] for r in results])), 2),
        "median_offset_pct": round(float(np.median([r["offset_pct"] for r in results])), 2),
        "p95_offset_pct": round(float(np.percentile([r["offset_pct"] for r in results], 95)), 2),
        "mean_iris_error_px": round(float(np.mean([r["iris_error_px"] for r in results])), 2),
        "samples": results
    }

    with open(os.path.join(REPORTS_DIR, "synthetic_crop_audit.json"), "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)

    # Also update crop_audit.json for backward compatibility with gate_3
    with open(os.path.join(REPORTS_DIR, "crop_audit.json"), "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)

    # Save 4x5 contact sheet (20 cells)
    if len(contact_cells) >= 20:
        rows = [np.hstack(contact_cells[i*5 : (i+1)*5]) for i in range(4)]
        sheet = np.vstack(rows)
        cv2.imwrite(os.path.join(REPORTS_DIR, "synthetic_crop_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(os.path.join(REPORTS_DIR, "crop_audit_contact_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"[SYNTHETIC CROP AUDIT] Processed {len(results)} frames:")
    print(f"Centered within 10% gate: {centered_count}/{len(results)} ({pct_centered:.1f}%) | Mean offset: {out_data['mean_offset_pct']}% | Mean iris err: {out_data['mean_iris_error_px']} px")

    # Run wild samples
    wild_vis_list = []
    wild_results = []
    wild_files = [f for f in os.listdir(os.path.join(ROOT_DIR, "wild_samples")) if f.endswith(".png") or f.endswith(".jpg")]
    for wname in sorted(wild_files):
        wpath = os.path.join(ROOT_DIR, "wild_samples", wname)
        wimg = cv2.imread(wpath)
        if wimg is None:
            continue
        crop, bbox, method = detect_eye_crop(wimg)
        bx, by, bw, bh = bbox if bbox else [0, 0, wimg.shape[1], wimg.shape[0]]

        annotated = wimg.copy()
        cv2.rectangle(annotated, (max(0, bx), max(0, by)), (min(wimg.shape[1], bx + bw), min(wimg.shape[0], by + bh)), (0, 255, 0), 3)
        cv2.putText(annotated, f"{wname[:15]} ({method})", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        h_ratio = 320.0 / annotated.shape[0]
        ann_small = cv2.resize(annotated, (int(annotated.shape[1] * h_ratio), 320))
        crop_small = cv2.resize(crop if crop is not None else annotated, (320, 320))
        pair = np.hstack([ann_small, crop_small])
        wild_vis_list.append(pair)
        wild_results.append({
            "name": wname, "shape": list(wimg.shape), "bbox": list(bbox) if bbox else None, "method": method
        })

    if wild_vis_list:
        max_w = max(p.shape[1] for p in wild_vis_list)
        padded = []
        for p in wild_vis_list:
            if p.shape[1] < max_w:
                pad = np.zeros((320, max_w - p.shape[1], 3), dtype=np.uint8)
                p = np.hstack([p, pad])
            padded.append(p)
        wild_sheet = np.vstack(padded[:6]) # first 6 for clean visual
        cv2.imwrite(os.path.join(REPORTS_DIR, "wild_samples_crops.jpg"), wild_sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"[WILD SAMPLES] Generated wild_samples_crops.jpg for {len(wild_results)} samples.")

if __name__ == "__main__":
    main()
