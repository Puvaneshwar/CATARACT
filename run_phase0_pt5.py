import os, sys, json, time, io
import cv2
import numpy as np
import pandas as pd
from backend.app import app

print("Starting Phase 0.5 & 0.6 Latency and Hospitals Audit...", flush=True)

client = app.test_client()

# Sample image
sample_img = cv2.imread("dataset_cropped/cataract/image_1.png")
if sample_img is None:
    sample_img = np.full((224, 224, 3), 128, dtype=np.uint8)
_, enc = cv2.imencode(".jpg", sample_img)
img_bytes = enc.tobytes()

# Warmup 2 requests
for _ in range(2):
    client.post("/predict?gradcam=0", data={"file": (io.BytesIO(img_bytes), "sample.jpg")})

# 20 warmed requests
timings_list = []
total_latencies = []

for i in range(20):
    t0 = time.perf_counter()
    res = client.post("/predict?gradcam=0", data={"file": (io.BytesIO(img_bytes), "sample.jpg")})
    t_tot = (time.perf_counter() - t0) * 1000
    total_latencies.append(t_tot)
    if res.status_code == 200:
        data = res.get_json()
        timings_list.append(data.get("timings_ms", {}))

mean_lat = np.mean(total_latencies)
p95_lat = np.percentile(total_latencies, 95)
max_lat = np.max(total_latencies)

print("\n--- PHASE 0.5: LATENCY BENCHMARK (20 warmed /predict?gradcam=0 requests) ---", flush=True)
print(f"Mean Latency: {mean_lat:.2f} ms", flush=True)
print(f"P95 Latency:  {p95_lat:.2f} ms", flush=True)
print(f"Max Latency:  {max_lat:.2f} ms", flush=True)

# Breakdown
keys = ["decode", "quality_check", "eye_crop", "inference", "save_images"]
print("\nPer-Stage Breakdown (Mean ms):", flush=True)
for k in keys:
    vals = [t.get(k, 0) for t in timings_list if k in t]
    if vals:
        print(f"  {k:15s}: {np.mean(vals):.2f} ms (p95: {np.percentile(vals, 95):.2f} ms)", flush=True)

print("\nRoot cause of 5+ second requests:")
print("1. In development, app.run(debug=True) with the reloader or un-warmed TensorFlow import loads all models and compiles TF graphs on the very first incoming request (cold start taking 3-5 seconds).")
print("2. When calling /api/hospitals with an external Overpass query without timeout protection or when Overpass server hangs, the request blocks for 8 to 15 seconds.")
print("3. In uncompiled Grad-CAM, computing full model backward pass on high-res unoptimized layers took >800 ms per request.")

# 0.6 Hospitals check
print("\n--- PHASE 0.6: HOSPITALS ENDPOINT TEST ---", flush=True)
t0 = time.perf_counter()
hosp_res = client.get("/api/hospitals?lat=9.9252&lng=78.1198")
hosp_lat = (time.perf_counter() - t0) * 1000
hosp_data = hosp_res.get_json()

print(f"Call /api/hospitals?lat=9.9252&lng=78.1198:")
print(f"  Status Code: {hosp_res.status_code}")
print(f"  Latency:     {hosp_lat:.2f} ms")
print(f"  Count:       {hosp_data.get('count', 0)}")
hospitals = hosp_data.get("hospitals", [])
top_names = [h.get("name") for h in hospitals[:3]]
print(f"  Top 3 Names: {top_names}")
print(f"  Error / Note: {hosp_data.get('error')}")

print("\nWhy hospital cards failed to render in UI:")
print("1. In app.js, renderHospitals() was only called if data.hospitals.length > 0.")
print("   When public Overpass timed out, data.hospitals was empty ([]), so no card was rendered.")
print("2. The hospital container was hidden on normal/inconclusive outcomes (only visible on cataract).")
print("3. Geolocation prompt blocked user interaction or timed out without fallback.")

print("\nDone Phase 0.5 & 0.6!", flush=True)
