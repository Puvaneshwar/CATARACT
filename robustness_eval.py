import os
import sys
import json
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.special import expit

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

def apply_perturbation(image, p_type, level):
    """
    Applies image perturbation to image (float32 [0, 255]).
    Returns perturbed image float32 [0, 255].
    """
    img = image.copy()
    if p_type == "brightness":
        # level: multiplier e.g. 0.6 to 1.4
        img = np.clip(img * level, 0.0, 255.0)
    elif p_type == "contrast":
        # level: multiplier around mean 128
        mean = 128.0
        img = np.clip((img - mean) * level + mean, 0.0, 255.0)
    elif p_type == "gamma":
        # level: gamma value e.g. 0.7 to 1.4
        inv_gamma = 1.0 / max(level, 1e-4)
        norm = img / 255.0
        img = np.clip((norm ** inv_gamma) * 255.0, 0.0, 255.0)
    elif p_type == "white_balance":
        # level: -2 (cool) to +2 (warm)
        # Shift R channel vs B channel
        b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        r = np.clip(r * (1.0 + level * 0.15), 0.0, 255.0)
        b = np.clip(b * (1.0 - level * 0.15), 0.0, 255.0)
        img = np.stack([b, g, r], axis=-1)
    elif p_type == "gaussian_blur":
        # level: kernel size e.g. 0, 3, 5, 7, 9
        k = int(level)
        if k > 1:
            img = cv2.GaussianBlur(img, (k, k), 0)
    elif p_type == "jpeg_quality":
        # level: jpeg quality e.g. 100, 75, 50, 30, 15
        q = int(level)
        if q < 100:
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), q]
            _, enc = cv2.imencode(".jpg", img.astype(np.uint8), encode_param)
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            img = dec.astype(np.float32)
    elif p_type == "gaussian_noise":
        # level: noise std e.g. 0.0, 10.0, 20.0, 35.0
        if level > 0:
            noise = np.random.normal(0, level, img.shape).astype(np.float32)
            img = np.clip(img + noise, 0.0, 255.0).astype(np.float32)
    elif p_type == "zoom_out":
        # level: zoom factor e.g. 1.0 to 2.5
        # Shrink image by factor, pad with reflection
        z = float(level)
        if z > 1.0:
            h, w = img.shape[:2]
            new_h, new_w = int(h / z), int(w / z)
            shrunk = cv2.resize(img, (new_w, new_h))
            pad_top = (h - new_h) // 2
            pad_bottom = h - new_h - pad_top
            pad_left = (w - new_w) // 2
            pad_right = w - new_w - pad_left
            img = cv2.copyMakeBorder(shrunk, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REFLECT)
            img = cv2.resize(img, (w, h)).astype(np.float32)
            
    return img.astype(np.float32)

def evaluate_model_robustness(model_path, calib_path, output_json, sample_size=60):
    model = tf.keras.models.load_model(model_path, compile=False)
    with open(calib_path) as f:
        cal = json.load(f)
    coef = float(cal.get("coef", 1.0))
    intercept = float(cal.get("intercept", 0.0))
    threshold = float(cal.get("optimal_threshold", 0.5))
    
    df = pd.read_csv("dataset_train_val.csv")
    cats = df[df["label"] == "cataract"].head(sample_size // 2)
    norms = df[df["label"] == "normal"].head(sample_size // 2)
    sample_df = pd.concat([cats, norms]).reset_index(drop=True)
    
    images = []
    labels = []
    for _, row in sample_df.iterrows():
        p = row["filepath"]
        im = cv2.imread(p)
        if im is None: continue
        im = cv2.resize(im, (224, 224))
        images.append(im.astype(np.float32))
        labels.append(1 if row["label"].lower() == "cataract" else 0)
        
    y_true = np.array(labels)
    N = len(y_true)
    print(f"[INFO] Running robustness suite on {N} validation samples with model '{model_path}'...")
    
    perturbations = {
        "brightness": [0.6, 0.8, 1.0, 1.2, 1.4],
        "contrast": [0.6, 0.8, 1.0, 1.2, 1.4],
        "gamma": [0.7, 0.85, 1.0, 1.2, 1.4],
        "white_balance": [-2, -1, 0, 1, 2],
        "gaussian_blur": [0, 3, 5, 7, 9],
        "jpeg_quality": [100, 75, 50, 35, 20],
        "gaussian_noise": [0.0, 8.0, 16.0, 25.0, 35.0],
        "zoom_out": [1.0, 1.3, 1.6, 2.0, 2.5]
    }
    
    curves = {}
    total_acc_sum = 0.0
    total_conditions = 0
    
    for p_name, levels in perturbations.items():
        levels_data = []
        for lvl in levels:
            p_batch = []
            for im in images:
                p_im = apply_perturbation(im, p_name, lvl)
                rgb = cv2.cvtColor(p_im, cv2.COLOR_BGR2RGB).astype(np.float32)
                p_batch.append(rgb)
            p_batch = np.array(p_batch, dtype=np.float32)
            raw = model(p_batch, training=False)[:, 0].numpy()
            raw_c = np.clip(raw, 1e-7, 1.0 - 1e-7)
            logits = np.log(raw_c / (1.0 - raw_c))
            p_preds = expit(coef * logits + intercept)
                
            y_pred = (p_preds >= threshold).astype(int)
            acc = float(np.mean(y_pred == y_true))
            brier = float(np.mean((p_preds - y_true)**2))
            
            levels_data.append({
                "level": lvl,
                "accuracy": round(acc, 4),
                "accuracy_pct": round(acc * 100, 2),
                "brier_score": round(brier, 4)
            })
            total_acc_sum += acc
            total_conditions += 1
            
        curves[p_name] = levels_data
        print(f"  * {p_name:<16}: Level {levels[0]}->{levels[-1]} Acc: {levels_data[0]['accuracy_pct']:.1f}% -> {levels_data[-1]['accuracy_pct']:.1f}%")
        
    overall_mean_acc = total_acc_sum / max(1, total_conditions)
    report = {
        "model_path": model_path,
        "sample_size": N,
        "overall_mean_robustness_accuracy": round(overall_mean_acc, 4),
        "overall_mean_robustness_accuracy_pct": round(overall_mean_acc * 100, 2),
        "degradation_curves": curves
    }
    
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[SUCCESS] Saved robustness curves to {output_json} (Mean Robustness Acc: {overall_mean_acc*100:.2f}%)")
    return report

if __name__ == "__main__":
    m_path = sys.argv[1] if len(sys.argv) > 1 else "cataract_model.h5"
    c_path = sys.argv[2] if len(sys.argv) > 2 else "calibration.json"
    out_j = sys.argv[3] if len(sys.argv) > 3 else "reports/robustness_v1.json"
    evaluate_model_robustness(m_path, c_path, out_j)
