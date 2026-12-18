import os
import cv2
import numpy as np
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

MODEL_PATH = os.path.join(BASE_DIR, "cataract_model.h5")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(ROOT_DIR, "cataract_model.h5")

IMG_SIZE = 224

model = None
try:
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"[SUCCESS] Model loaded successfully from {MODEL_PATH}")
    else:
        print(f"[ERROR] Model file not found at {MODEL_PATH}")
except Exception as e:
    print(f"[ERROR] Could not load model: {e}")


def generate_gradcam(image_path, output_path="gradcam_output.jpg", target_class="cataract"):
    """
    Generate Grad-CAM explanation heatmap for an input eye image.
    Targets Cataract (class 1) by default to visualize features indicating cataract.
    """
    if model is None:
        print("Error: Model is not loaded.")
        return None

    orig_img = cv2.imread(image_path)
    if orig_img is None:
        print(f"Error: Could not load image from {image_path}")
        return None

    orig_height, orig_width = orig_img.shape[:2]

    # Preprocessing
    img_resized = cv2.resize(orig_img, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_array = np.expand_dims(img_rgb.astype(np.float32), axis=0)

    # Find best conv layer, dropout, and dense_1 for linear pre-sigmoid logit
    last_conv_layer = None
    for name in ("block6a_expand_activation", "top_conv"):
        try:
            last_conv_layer = model.get_layer(name)
            break
        except ValueError:
            continue

    if last_conv_layer is None:
        for layer in reversed(model.layers):
            if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
                last_conv_layer = layer
                break

    if last_conv_layer is None:
        print("Error: Could not find convolutional layer for Grad-CAM.")
        return None

    try:
        dense_1_layer = model.get_layer("dense_1")
        dropout_layer = model.get_layer("dropout")
        dense_w, dense_b = dense_1_layer.weights
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[last_conv_layer.output, dropout_layer.output, model.output]
        )
        use_logit = True
    except Exception:
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[last_conv_layer.output, model.output]
        )
        use_logit = False

    with tf.GradientTape() as tape:
        if use_logit:
            conv_outputs, drop_outputs, predictions = grad_model(img_array, training=False)
            logit = tf.matmul(drop_outputs, dense_w) + dense_b
            # Target cataract (+logit) if explaining cataract, else normal (-logit)
            loss = logit[0, 0] if target_class.lower() == "cataract" else -logit[0, 0]
        else:
            conv_outputs, predictions = grad_model(img_array, training=False)
            cataract_prob = predictions[:, 0]
            loss = cataract_prob if target_class.lower() == "cataract" else (1.0 - cataract_prob)

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        print("Error: Gradient computation failed.")
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.maximum(tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1), 0.0)
    max_val = tf.reduce_max(heatmap)
    max_val_float = float(max_val.numpy())

    heatmap_np = heatmap.numpy()
    if not np.isfinite(heatmap_np).all() or max_val_float <= 1e-10:
        print("Warning: Heatmap was blank or invalid.")
        return None

    p99 = np.percentile(heatmap_np, 99)
    norm_denom = p99 if p99 > 1e-8 else max_val_float
    heatmap_norm = np.clip(heatmap_np / norm_denom, 0.0, 1.0)
    heatmap_resized = cv2.resize(heatmap_norm, (orig_width, orig_height), interpolation=cv2.INTER_CUBIC)
    heatmap_smooth = cv2.GaussianBlur(heatmap_resized, (0, 0), 3.0)
    heatmap_smooth = np.clip(heatmap_smooth, 0.0, 1.0)

    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_smooth), cv2.COLORMAP_JET)
    mask = (heatmap_smooth > 0.35)[:, :, None]

    alpha = 0.45
    overlay = orig_img.copy()
    blended = cv2.addWeighted(orig_img, 1.0 - alpha, heatmap_colored, alpha, 0)
    overlay[mask[:, :, 0]] = blended[mask[:, :, 0]]

    cv2.imwrite(output_path, overlay)
    print(f"[SUCCESS] Grad-CAM saved as {output_path}")
    return output_path


if __name__ == "__main__":
    import sys
    test_img = sys.argv[1] if len(sys.argv) > 1 else "dataset_cropped/cataract/image_100.png"
    if os.path.exists(test_img):
        generate_gradcam(test_img)
    else:
        print(f"Image not found: {test_img}")
