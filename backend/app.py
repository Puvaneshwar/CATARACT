from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
import cv2
import os

app = Flask(__name__)

# CONFIGURATION
# Use relative path for flexibility (backend/cataract_model.h5)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "cataract_model.h5")
IMG_SIZE = 224
GRADCAM_FOLDER = os.path.join(BASE_DIR, "static")

# Load Model
model = None
try:
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"✅ Model loaded successfully from {MODEL_PATH}")
    else:
        # Fallback to root if not found in backend
        ROOT_MODEL_PATH = os.path.join(BASE_DIR, "..", "cataract_model.h5")
        if os.path.exists(ROOT_MODEL_PATH):
             model = tf.keras.models.load_model(ROOT_MODEL_PATH)
             print(f"✅ Model loaded successfully from {ROOT_MODEL_PATH}")
        else:
             print(f"❌ Model not found at {MODEL_PATH} or {ROOT_MODEL_PATH}")

except Exception as e:
    print(f"❌ Error loading model: {e}")

@app.route("/")
def home():
    return render_template("index.html")

def check_image_quality(image, threshold=100):
    """Rejects blurry images using Laplacian Variance."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    score = cv2.Laplacian(gray, cv2.CV_64F).var()
    return score, score >= threshold

def generate_gradcam(img_array, img_original):
    try:
        # Try finding the target layer
        target_layer_name = "top_conv"
        last_conv_layer = None
        
        try:
            last_conv_layer = model.get_layer(target_layer_name)
        except ValueError:
            # Fallback for EfficientNetB0
            try:
                last_conv_layer = model.get_layer("top_activation")
            except ValueError:
                 # Last resort: find last 4D layer
                 for layer in reversed(model.layers):
                     if len(layer.output_shape) == 4:
                         last_conv_layer = layer
                         break
        
        if last_conv_layer is None:
            print("Could not find suitable conv layer for Grad-CAM")
            return None

        grad_model = tf.keras.models.Model(
            [model.inputs],
            [last_conv_layer.output, model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            # Binary classification: focus on the output score
            loss = predictions[:, 0]

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # Use TF ops to keep it as a Tensor until we explicitly convert
        heatmap = tf.maximum(heatmap, 0)
        heatmap /= (tf.math.reduce_max(heatmap) + 1e-10) # Avoid div by zero

        # Convert to numpy now
        heatmap = heatmap.numpy()

        heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        # Superimpose
        superimposed_img = cv2.addWeighted(img_original, 0.6, heatmap, 0.4, 0)
        
        output_path = os.path.join(GRADCAM_FOLDER, "gradcam.jpg")
        cv2.imwrite(output_path, superimposed_img)
        return "/static/gradcam.jpg"
    except Exception as e:
        print(f"Grad-CAM Error: {e}")
        import traceback
        traceback.print_exc()
        return None

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if model is None:
            return jsonify({"error": "Model not loaded. Check server logs."}), 500

        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]
        
        # Save temp file
        img_path = "temp.jpg"
        file.save(img_path)

        # Load Image
        img = cv2.imread(img_path)
        
        # Validation
        if img is None:
            if os.path.exists(img_path):
                os.remove(img_path)
            return jsonify({"error": "Failed to load image. File may be corrupted or format not supported."}), 400
            
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        
        # 1. Quality Check
        blur_score, is_clear = check_image_quality(img, threshold=60) # Lower logic threshold for strict rejection
        
        # Ensure native types for JSON
        blur_score = float(blur_score)
        
        # soft check for UI feedback (using orig threshold idea of ~100)
        quality_status = "Good Image Quality" if blur_score > 100 else "Low Image Quality - Results may be unreliable"
        quality_color = "green" if blur_score > 100 else "orange"

        # Only hard reject if it's extremely bad (e.g. < 10) or just proceed with warning as requested
        # User asked for "Show ... status badge". Implies proceeding.
        
        # Preprocess
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_norm = img_rgb / 255.0
        img_array = np.expand_dims(img_norm, axis=0)

        # 2. Ensemble Prediction (Original + Flip)
        pred_1 = model.predict(img_array)[0][0]
        
        img_flip = cv2.flip(img_rgb, 1)
        img_flip_norm = img_flip / 255.0
        img_flip_array = np.expand_dims(img_flip_norm, axis=0)
        pred_2 = model.predict(img_flip_array)[0][0]
        
        final_pred = (pred_1 + pred_2) / 2.0
        cataract_confidence = float(final_pred) # Convert to native float
        
        # 3. Symptom Integration
        symptoms_score = 0
        if request.form.get("blurred_vision") == "yes": symptoms_score += 0.2
        if request.form.get("glare") == "yes": symptoms_score += 0.2
        if request.form.get("sensitivity") == "yes": symptoms_score += 0.2
        
        # Final Weighted Score
        final_risk_score = (cataract_confidence * 0.7) + (symptoms_score * 0.3) if cataract_confidence > 0.3 else cataract_confidence

        # 4. Risk Levels
        if final_risk_score > 0.7:
            risk_label = "High Risk of Cataract"
            action = "Consult an Ophthalmologist immediately."
        elif final_risk_score > 0.4:
            risk_label = "Moderate Risk"
            action = "Monitor symptoms and schedule a checkup."
        else:
            risk_label = "Low Risk / Normal"
            action = "Eyes seem healthy. Maintenance recommended."

        # 5. Grad-CAM
        heatmap_path = generate_gradcam(img_array, img_rgb)

        if os.path.exists(img_path):
            os.remove(img_path)

        return jsonify({
            "result": risk_label,
            "action": action,
            "confidence": f"{cataract_confidence*100:.1f}%",
            "heatmap": heatmap_path,
            "is_cataract": bool(cataract_confidence > 0.5), # Explicit bool conversion
            "quality_status": quality_status,
            "quality_color": quality_color,
            "blur_score": blur_score
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        if os.path.exists("temp.jpg"):
             try: os.remove("temp.jpg")
             except: pass
        return jsonify({"error": f"Internal Server Error: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True)
