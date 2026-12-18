import os, sys, json
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

print("Starting Phase 0.4 Grad-CAM Layer Audit...", flush=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TV_CSV = os.path.join(BASE_DIR, "dataset_train_val.csv")
MODEL_PATH = os.path.join(BASE_DIR, "cataract_model.h5")

model = tf.keras.models.load_model(MODEL_PATH)

# Candidate layers:
# 1. 'top_conv' (current, 7x7)
# 2. 'block6a_expand_activation' (14x14)
# Check availability
layer_names = [l.name for l in model.layers]
print(f"'top_conv' in model: {'top_conv' in layer_names}", flush=True)
print(f"'block6a_expand_activation' in model: {'block6a_expand_activation' in layer_names}", flush=True)

layer_top = model.get_layer("top_conv")
layer_b6 = model.get_layer("block6a_expand_activation")

grad_model_top = tf.keras.models.Model(model.inputs, [layer_top.output, model.output])
grad_model_b6 = tf.keras.models.Model(model.inputs, [layer_b6.output, model.output])

@tf.function
def compute_standard_gradcam(grad_m, x, is_cataract):
    with tf.GradientTape() as tape:
        conv_outs, preds = grad_m(x, training=False)
        target = preds[:, 0] if is_cataract else (1.0 - preds[:, 0])
    grads = tape.gradient(target, conv_outs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.maximum(tf.reduce_sum(conv_outs[0] * pooled_grads, axis=-1), 0.0)
    return cam

@tf.function
def compute_gradcam_plus_plus(grad_m, x, is_cataract):
    with tf.GradientTape() as tape1:
        with tf.GradientTape() as tape2:
            with tf.GradientTape() as tape3:
                conv_outs, preds = grad_m(x, training=False)
                score = preds[:, 0] if is_cataract else (1.0 - preds[:, 0])
            first_grads = tape3.gradient(score, conv_outs)
        second_grads = tape2.gradient(first_grads, conv_outs)
    third_grads = tape1.gradient(second_grads, conv_outs)

    # Grad-CAM++ weighting coefficients
    # alpha_k^c = (second_grads) / (2 * second_grads + sum(conv_outs * third_grads) + eps)
    eps = 1e-7
    sum_a3 = tf.reduce_sum(conv_outs * third_grads, axis=(1, 2), keepdims=True)
    denom = 2.0 * second_grads + sum_a3
    denom = tf.where(denom != 0.0, denom, eps)
    alphas = second_grads / denom

    relu_first_grads = tf.maximum(first_grads, 0.0)
    weights = tf.reduce_sum(alphas * relu_first_grads, axis=(1, 2))
    
    cam = tf.maximum(tf.reduce_sum(conv_outs[0] * weights[0], axis=-1), 0.0)
    return cam

df_tv = pd.read_csv(TV_CSV)
cat_samples = df_tv[df_tv["label"] == "cataract"].head(15)
norm_samples = df_tv[df_tv["label"] == "normal"].head(15)
audit_samples = pd.concat([cat_samples, norm_samples]).reset_index(drop=True)

focus_top = []
focus_b6 = []
focus_b6_plus = []

os.makedirs("doc/gradcam_audit", exist_ok=True)
contact_sheets = []

def calc_lens_focus(heatmap):
    # fraction of heatmap mass inside central disk (radius 0.30 x side)
    h, w = heatmap.shape
    cy, cx = h / 2.0, w / 2.0
    r = 0.30 * min(h, w)
    y, x = np.ogrid[:h, :w]
    mask = ((x - cx)**2 + (y - cy)**2) <= (r**2)
    total_mass = float(np.sum(heatmap))
    if total_mass <= 1e-7:
        return 0.0
    lens_mass = float(np.sum(heatmap[mask]))
    return lens_mass / total_mass

for idx, row in audit_samples.iterrows():
    fp = row["filepath"]
    if not os.path.isabs(fp):
        fp = os.path.join(BASE_DIR, fp)
    img = cv2.imread(fp)
    if img is None:
        continue
    img_224 = cv2.resize(img, (224, 224))
    rgb = cv2.cvtColor(img_224, cv2.COLOR_BGR2RGB).astype(np.float32)
    inp = np.expand_dims(rgb, 0)
    is_cat = (row["label"] == "cataract")

    # (a) top_conv
    cam_a = compute_standard_gradcam(grad_model_top, inp, tf.constant(is_cat)).numpy()
    if np.max(cam_a) > 0: cam_a = cam_a / np.max(cam_a)
    cam_a_res = cv2.resize(cam_a, (224, 224), interpolation=cv2.INTER_CUBIC)
    f_a = calc_lens_focus(cam_a_res)
    focus_top.append(f_a)

    # (b) block6a_expand_activation
    cam_b = compute_standard_gradcam(grad_model_b6, inp, tf.constant(is_cat)).numpy()
    if np.max(cam_b) > 0: cam_b = cam_b / np.max(cam_b)
    cam_b_res = cv2.resize(cam_b, (224, 224), interpolation=cv2.INTER_CUBIC)
    f_b = calc_lens_focus(cam_b_res)
    focus_b6.append(f_b)

    # (c) Grad-CAM++ on block6a
    cam_c = compute_gradcam_plus_plus(grad_model_b6, inp, tf.constant(is_cat)).numpy()
    if np.max(cam_c) > 0: cam_c = cam_c / np.max(cam_c)
    cam_c_res = cv2.resize(cam_c, (224, 224), interpolation=cv2.INTER_CUBIC)
    f_c = calc_lens_focus(cam_c_res)
    focus_b6_plus.append(f_c)

    # Save visualization for first 6 images
    if idx < 6:
        # render overlays: threshold > 0.35, alpha 0.45
        def make_overlay(base, hmap):
            h_vis = np.clip(hmap, 0, 1)
            # Clip at 99th percentile
            p99 = np.percentile(h_vis, 99)
            if p99 > 0: h_vis = np.clip(h_vis / p99, 0, 1)
            # mask > 0.35
            colored = cv2.applyColorMap(np.uint8(255 * h_vis), cv2.COLORMAP_JET)
            mask = (h_vis > 0.35)[:, :, None]
            out = base.copy()
            out[mask[:,:,0]] = cv2.addWeighted(base, 0.55, colored, 0.45, 0)[mask[:,:,0]]
            return out

        ov_a = make_overlay(img_224, cam_a_res)
        ov_b = make_overlay(img_224, cam_b_res)
        ov_c = make_overlay(img_224, cam_c_res)
        sheet = np.hstack([img_224, ov_a, ov_b, ov_c])
        cv2.imwrite(f"doc/gradcam_audit/sample_{idx}_{row['label']}.jpg", sheet)

print(f"GRAD-CAM AUDIT RESULTS (30 train/val samples):", flush=True)
print(f"  (a) top_conv (7x7)                   -> Mean Lens Focus: {np.mean(focus_top):.4f}, Median: {np.median(focus_top):.4f}", flush=True)
print(f"  (b) block6a_expand_activation (14x14) -> Mean Lens Focus: {np.mean(focus_b6):.4f}, Median: {np.median(focus_b6):.4f}", flush=True)
print(f"  (c) Grad-CAM++ on block6a (14x14)    -> Mean Lens Focus: {np.mean(focus_b6_plus):.4f}, Median: {np.median(focus_b6_plus):.4f}", flush=True)

# Compute LENS_FOCUS_MIN (10th percentile of correctly classified cataract train/val images)
cat_focus_b6 = focus_b6[:15]
lens_focus_min = float(np.percentile(cat_focus_b6, 10))
print(f"LENS_FOCUS_MIN (10th percentile on cataract samples): {lens_focus_min:.4f}", flush=True)

with open("phase0_gradcam_audit.json", "w") as f:
    json.dump({
        "mean_lens_focus_top_conv": float(np.mean(focus_top)),
        "mean_lens_focus_block6a": float(np.mean(focus_b6)),
        "mean_lens_focus_block6a_plus": float(np.mean(focus_b6_plus)),
        "lens_focus_min": lens_focus_min
    }, f, indent=2)

print("Phase 0.4 audit complete!", flush=True)
