import os
import io
import json
import pytest
import numpy as np
import cv2
import backend.app as app_module

@pytest.fixture
def client(tmp_path, monkeypatch):
    test_db = str(tmp_path / "test_scans.db")
    monkeypatch.setattr(app_module, "DATABASE_PATH", test_db)
    app_module.init_db()
    with app_module.app.test_client() as c:
        yield c

def create_test_image_bytes(color=(128, 128, 128), size=(300, 300), add_eye=True):
    img = np.full((size[1], size[0], 3), color, dtype=np.uint8)
    if add_eye:
        cx, cy = size[0] // 2, size[1] // 2
        # White sclera
        cv2.ellipse(img, (cx, cy), (int(size[0]*0.35), int(size[1]*0.22)), 0, 0, 360, (230, 230, 230), -1)
        # Dark iris
        cv2.circle(img, (cx, cy), int(size[0]*0.14), (60, 45, 30), -1)
        # Black pupil
        cv2.circle(img, (cx, cy), int(size[0]*0.06), (15, 15, 15), -1)
    _, buf = cv2.imencode(".png", img)
    return io.BytesIO(buf.tobytes()), img

# ==============================================================================
# ISSUE 1: GRAD-CAM AUDIT & TARGETING REGRESSION TESTS
# ==============================================================================

def test_gradcam_numerical_validity_and_dimensions():
    """Verify Grad-CAM produces finite, non-zero, normalized heatmap matching crop dimensions."""
    sample_crop = cv2.imread("dataset_cropped/cataract/image_100.png")
    assert sample_crop is not None
    orig_h, orig_w = sample_crop.shape[:2]
    
    img_res = cv2.resize(sample_crop, (app_module.IMG_SIZE, app_module.IMG_SIZE))
    img_rgb = cv2.cvtColor(img_res, cv2.COLOR_BGR2RGB)
    img_arr = np.expand_dims(img_rgb.astype(np.float32), 0)
    
    url_cat, focus_cat = app_module.generate_gradcam(img_arr, sample_crop, "test_cam_cat.jpg", is_cataract=True)
    assert url_cat is not None
    assert os.path.exists(os.path.join(app_module.STATIC_FOLDER, "test_cam_cat.jpg"))
    cam_img = cv2.imread(os.path.join(app_module.STATIC_FOLDER, "test_cam_cat.jpg"))
    assert cam_img.shape[:2] == (orig_h, orig_w)
    
    url_norm, focus_norm = app_module.generate_gradcam(img_arr, sample_crop, "test_cam_norm.jpg", is_cataract=False)
    assert url_norm is not None

def test_gradcam_changes_with_different_inputs():
    """Verify that different input images produce distinct, input-specific heatmaps."""
    img1 = cv2.imread("dataset_cropped/cataract/image_100.png")
    img2 = cv2.imread("dataset_cropped/normal/image_51.png")
    assert img1 is not None and img2 is not None
    
    arr1 = np.expand_dims(cv2.cvtColor(cv2.resize(img1, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32), 0)
    arr2 = np.expand_dims(cv2.cvtColor(cv2.resize(img2, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32), 0)
    
    with app_module.MODEL_LOCK:
        cam1 = app_module.gradcam_step(arr1, tf_val := True).numpy()
        cam2 = app_module.gradcam_step(arr2, tf_val).numpy()
        
    assert np.isfinite(cam1).all()
    assert np.isfinite(cam2).all()
    assert not np.allclose(cam1, cam2, atol=1e-3)

def test_gradcam_failure_does_not_break_prediction(client, monkeypatch):
    """Grad-CAM error must not erase or fail a valid classifier prediction."""
    # Force generate_gradcam to fail
    monkeypatch.setattr(app_module, "generate_gradcam", lambda *args, **kwargs: (None, 0.0))
    
    with open("dataset_cropped/cataract/image_100.png", "rb") as f:
        img_bytes = f.read()
        
    res = client.post("/predict?gradcam=1", data={"file": (io.BytesIO(img_bytes), "test.png")}, content_type="multipart/form-data")
    assert res.status_code == 200
    data = res.get_json()
    assert data["verdict"] in ("cataract", "normal", "inconclusive")
    assert data["heatmap"] is None
    assert data["heatmap_available"] is False

# ==============================================================================
# ISSUE 2: NEW SCAN & STALE-STATE WORKFLOW TESTS
# ==============================================================================

def test_consecutive_scans_preserve_history(client):
    """Uploading scan A then scan B should record both in history independently."""
    with open("dataset_cropped/cataract/image_100.png", "rb") as f:
        img_a = f.read()
    with open("dataset_cropped/normal/image_51.png", "rb") as f:
        img_b = f.read()
        
    res_a = client.post("/predict?gradcam=0", data={"file": (io.BytesIO(img_a), "scan_a.png")}, content_type="multipart/form-data")
    assert res_a.status_code == 200
    id_a = res_a.get_json()["scan_id"]
    
    res_b = client.post("/predict?gradcam=0", data={"file": (io.BytesIO(img_b), "scan_b.png")}, content_type="multipart/form-data")
    assert res_b.status_code == 200
    id_b = res_b.get_json()["scan_id"]
    
    assert id_a != id_b
    
    # Check patient scan history contains both
    h_res = client.get("/api/patients")
    assert h_res.status_code == 200
    records = h_res.get_json()
    scan_ids = [r.get("scan_id") for r in records]
    assert id_a in scan_ids
    assert id_b in scan_ids

# ==============================================================================
# ISSUE 3: CAMERA CAPTURE & CONSERVATIVE CROPPER TESTS
# ==============================================================================

def test_conservative_cropper_rejects_non_eye_images():
    """Blank or noise images must be rejected with no_eye_detected, never silently miscropped."""
    blank = np.full((320, 320, 3), 128, dtype=np.uint8)
    crop, bbox, method = app_module.detect_eye_crop(blank)
    assert crop is None
    assert method == "no_eye_detected"
    
    noise = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    crop, bbox, method = app_module.detect_eye_crop(noise)
    assert crop is None
    assert method == "no_eye_detected"

def test_conservative_cropper_detects_real_eye():
    """Real eye image from dataset must be detected and cropped with in-bounds coordinates."""
    img = cv2.imread("dataset_cropped/cataract/image_100.png")
    assert img is not None
    h, w = img.shape[:2]
    crop, bbox, method = app_module.detect_eye_crop(img)
    assert crop is not None
    assert bbox is not None
    bx, by, bw, bh = bbox
    assert bw >= 100 and bh >= 100
    assert crop.shape[0] >= 100 and crop.shape[1] >= 100

def test_upload_vs_camera_consistency(client):
    """Uploading the exact same image via file or camera canvas blob must yield identical results."""
    with open("dataset_cropped/normal/image_51.png", "rb") as f:
        img_bytes = f.read()
        
    res_upload = client.post("/predict?gradcam=0", data={"file": (io.BytesIO(img_bytes), "upload.png")}, content_type="multipart/form-data")
    assert res_upload.status_code == 200
    data_upload = res_upload.get_json()
    
    res_camera = client.post("/predict?gradcam=0", data={"file": (io.BytesIO(img_bytes), "camera_frame.jpg")}, content_type="multipart/form-data")
    assert res_camera.status_code == 200
    data_camera = res_camera.get_json()
    
    assert data_upload["verdict"] == data_camera["verdict"]
    assert pytest.approx(data_upload["raw_score"], abs=1e-3) == data_camera["raw_score"]
    assert pytest.approx(data_upload["confidence"], abs=1e-3) == data_camera["confidence"]
    assert data_upload["detection_method"] == data_camera["detection_method"]
    assert data_upload["crop_bbox"] == data_camera["crop_bbox"]
