import os
import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH = "cataract_model.h5"
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

dense_1 = model.get_layer("dense_1")
dropout = model.get_layer("dropout")
block6a = model.get_layer("block6a_expand_activation")
W, b = dense_1.weights

grad_model = tf.keras.models.Model(
    inputs=model.inputs,
    outputs=[block6a.output, dropout.output, model.output]
)

def compute_cam(img_bgr, use_logit=True, is_cat=True):
    orig_h, orig_w = img_bgr.shape[:2]
    img_res = cv2.resize(img_bgr, (224, 224))
    img_rgb = cv2.cvtColor(img_res, cv2.COLOR_BGR2RGB)
    img_arr = np.expand_dims(img_rgb.astype(np.float32), 0)
    
    with tf.GradientTape() as tape:
        conv_out, drop_out, p_out = grad_model(img_arr, training=False)
        p = p_out[0, 0]
        logit = tf.matmul(drop_out, W) + b
        z = logit[0, 0]
        
        if use_logit:
            target = z if is_cat else -z
        else:
            target = p if is_cat else (1.0 - p)
            
    grads = tape.gradient(target, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.maximum(tf.reduce_sum(conv_out[0] * pooled_grads, axis=-1), 0.0).numpy()
    
    max_val = np.max(cam)
    if max_val <= 1e-9:
        return np.zeros((orig_h, orig_w), dtype=np.float32)
        
    p99 = np.percentile(cam, 99)
    cam_norm = np.clip(cam / (p99 if p99 > 0 else max_val), 0.0, 1.0)
    cam_resized = cv2.resize(cam_norm, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    cam_smooth = cv2.GaussianBlur(cam_resized, (0, 0), 3.0)
    return np.clip(cam_smooth, 0.0, 1.0)

test_imgs = [
    ("cataract_01", "dataset_cropped/cataract/image_100.png", True),
    ("normal_01", "dataset_cropped/normal/image_51.png", False),
    ("wild_05_phone", "wild_samples/wild_05_phone_selfie_cataract.png", True)
]

os.makedirs("reports/gradcam_audit", exist_ok=True)

for label, img_path, is_cat in test_imgs:
    img = cv2.imread(img_path)
    cam_prob = compute_cam(img, use_logit=False, is_cat=is_cat)
    cam_logit = compute_cam(img, use_logit=True, is_cat=is_cat)
    
    # Render overlays
    col_prob = cv2.applyColorMap(np.uint8(255 * cam_prob), cv2.COLORMAP_JET)
    col_logit = cv2.applyColorMap(np.uint8(255 * cam_logit), cv2.COLORMAP_JET)
    
    # Save comparison side by side: Original | Prob CAM | Logit CAM
    # ensure same height
    h, w = img.shape[:2]
    # resize if wild image is huge
    if w > 400:
        scale = 400.0 / w
        img_disp = cv2.resize(img, (400, int(h * scale)))
        col_prob_disp = cv2.resize(col_prob, (400, int(h * scale)))
        col_logit_disp = cv2.resize(col_logit, (400, int(h * scale)))
    else:
        img_disp = img
        col_prob_disp = col_prob
        col_logit_disp = col_logit
        
    over_prob = cv2.addWeighted(img_disp, 0.6, col_prob_disp, 0.4, 0)
    over_logit = cv2.addWeighted(img_disp, 0.6, col_logit_disp, 0.4, 0)
    
    pair = np.hstack([img_disp, over_prob, over_logit])
    cv2.imwrite(f"reports/gradcam_audit/{label}_comp.jpg", pair)
    
    # Measure lens focus (central 30% radius disk)
    cy, cx = h / 2.0, w / 2.0
    r = 0.30 * min(h, w)
    y, x = np.ogrid[:h, :w]
    mask = ((x - cx)**2 + (y - cy)**2) <= (r**2)
    
    f_prob = float(np.sum(cam_prob[mask])) / (float(np.sum(cam_prob)) + 1e-9)
    f_logit = float(np.sum(cam_logit[mask])) / (float(np.sum(cam_logit)) + 1e-9)
    
    print(f"\n[{label}]")
    print(f"Prob CAM Lens Focus:  {f_prob*100:.2f}%")
    print(f"Logit CAM Lens Focus: {f_logit*100:.2f}%")

print("\nAudit completed. Check reports/gradcam_audit/")
