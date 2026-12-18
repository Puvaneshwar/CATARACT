import io
import time
import cv2
import numpy as np
import pandas as pd
import backend.app as app

client = app.app.test_client()

# Prepare three distinct image types:
# 1. Full-face phone photo (synthetic 1200x1200 canvas with embedded face/eye)
real_sample = cv2.imread("dataset/normal/image_1.png")
if real_sample is None:
    real_sample = cv2.imread("backend/static/scan_624a1625d95e4f648af2bddd2a028a5f.jpg")
rh, rw = real_sample.shape[:2]

face_canvas = np.full((1200, 1200, 3), (175, 190, 215), dtype=np.uint8)
# Add some texture
noise = np.random.normal(0, 8, face_canvas.shape).astype(np.int16)
face_canvas = np.clip(face_canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
# Embed eye in upper portion (where face detector / Hough finds it)
face_canvas[400:400+rh, 450:450+rw] = real_sample
_, enc_face = cv2.imencode(".jpg", face_canvas)

# 2. Close-up eye (real uncropped close-up photo)
closeup_img = cv2.imread("backend/static/scan_624a1625d95e4f648af2bddd2a028a5f.jpg")
_, enc_closeup = cv2.imencode(".jpg", closeup_img)

# 3. Tight macro eye (from dataset)
macro_img = cv2.imread("dataset/cataract/image_1.png")
if macro_img is None:
    macro_img = closeup_img
_, enc_macro = cv2.imencode(".jpg", macro_img)

test_sets = [
    ("1. Full-Face Phone Photo (1200x1200)", enc_face, "face.jpg"),
    ("2. Close-up Eye Photograph (115x154)", enc_closeup, "closeup.jpg"),
    ("3. Tight Macro Slit-Lamp Eye", enc_macro, "macro.jpg")
]

# Global Warmup
for _ in range(3):
    client.post("/predict?gradcam=0", data={"file": (io.BytesIO(enc_closeup.tobytes()), "warmup.jpg")}, content_type="multipart/form-data")

print("================================================================================")
print("BENCHMARK: 20 WARMED FULL HTTP REQUESTS OF /predict?gradcam=0 PER IMAGE TYPE")
print("================================================================================")

for title, enc_bytes, fname in test_sets:
    totals = []
    crops = []
    preps = []
    infs = []
    saves = []
    methods = []

    for i in range(20):
        t0 = time.perf_counter()
        res = client.post(
            "/predict?gradcam=0",
            data={"file": (io.BytesIO(enc_bytes.tobytes()), fname)},
            content_type="multipart/form-data"
        )
        t_tot = (time.perf_counter() - t0) * 1000
        totals.append(t_tot)
        d = res.get_json()
        timings = d.get("timings_ms", {})
        crops.append(timings.get("detect_crop", 0.0))
        preps.append(timings.get("preprocess", 0.0))
        infs.append(timings.get("inference", 0.0))
        saves.append(timings.get("save_images", 0.0))
        methods.append(d.get("detection_method", "unknown"))

    print(f"\n--- {title} ---")
    print(f"Detection Method Used: {set(methods)}")
    print(f"Total Request Latency : Mean={np.mean(totals):6.2f} ms | P95={np.percentile(totals, 95):6.2f} ms | Max={np.max(totals):6.2f} ms")
    print(f"  - detect_crop Time  : Mean={np.mean(crops):6.2f} ms | P95={np.percentile(crops, 95):6.2f} ms | Max={np.max(crops):6.2f} ms")
    print(f"  - preprocess Time   : Mean={np.mean(preps):6.2f} ms | P95={np.percentile(preps, 95):6.2f} ms | Max={np.max(preps):6.2f} ms")
    print(f"  - model inference   : Mean={np.mean(infs):6.2f} ms | P95={np.percentile(infs, 95):6.2f} ms | Max={np.max(infs):6.2f} ms")
    print(f"  - save_images       : Mean={np.mean(saves):6.2f} ms | P95={np.percentile(saves, 95):6.2f} ms | Max={np.max(saves):6.2f} ms")

print("\n================================================================================")
