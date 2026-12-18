import time
import json
import urllib.request
import urllib.error
import os
import statistics

URL = "http://127.0.0.1:5000/predict?gradcam=0"

def post_multipart(url, filepath):
    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
    with open(filepath, "rb") as f:
        file_bytes = f.read()
    filename = os.path.basename(filepath)
    ext = os.path.splitext(filename)[1].lower()
    content_type = "image/png" if ext == ".png" else "image/jpeg"
    
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("latin1") + file_bytes + f"\r\n--{boundary}--\r\n".encode("latin1")
    
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}"
    })
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=15) as res:
            resp_data = json.loads(res.read())
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return elapsed_ms, resp_data
    except urllib.error.HTTPError as e:
        print(f"ERROR on {filepath}: HTTP {e.code}: {e.read().decode()}")
        raise

samples = {
    "Full-face phone photo": "wild_samples/wild_05_phone_selfie_cataract.png",
    "Close-up eye": "dataset_cropped/cataract/image_100.png",
    "Tight macro eye": "wild_samples/wild_10_normal_macro.png"
}

results = {}

for label, path in samples.items():
    if not os.path.exists(path):
        print(f"Path not found: {path}")
        continue
    print(f"Benchmarking {label} ({path})...")
    # Warm up 2 requests
    for _ in range(2):
        post_multipart(URL, path)
        
    timings = []
    stage_breakdowns = []
    for _ in range(20):
        t, data = post_multipart(URL, path)
        timings.append(t)
        stage_breakdowns.append(data.get("timings_ms", {}))
        
    results[label] = {
        "mean_ms": round(statistics.mean(timings), 2),
        "median_ms": round(statistics.median(timings), 2),
        "p95_ms": round(sorted(timings)[int(len(timings)*0.95)], 2),
        "max_ms": round(max(timings), 2),
        "stages": {
            k: round(statistics.mean([s.get(k, 0) for s in stage_breakdowns]), 2)
            for k in stage_breakdowns[0]
        } if stage_breakdowns else {}
    }

print("\nRESULTS:")
print(json.dumps(results, indent=2))
with open("reports/benchmark_latency.json", "w") as f:
    json.dump(results, f, indent=2)
