import io
import os
import pytest
import numpy as np
import cv2
from backend import app as app_module

@pytest.fixture
def client():
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as client:
        yield client

# 1. Grad-CAM correctness, layer, and numerical validity
def test_gradcam_mathematical_validity_and_shape():
    """Grad-CAM must produce finite non-trivial heatmaps matching the crop dimensions."""
    eye_img = cv2.imread("dataset_cropped/cataract/image_100.png")
    assert eye_img is not None
    model_bgr = cv2.resize(eye_img, (224, 224))
    rgb = cv2.cvtColor(model_bgr, cv2.COLOR_BGR2RGB)
    img_array = np.expand_dims(rgb.astype(np.float32), axis=0)

    url, lens_focus = app_module.generate_gradcam(img_array, eye_img, "test_gradcam_valid.jpg", is_cataract=True)
    assert url is not None
    assert isinstance(lens_focus, float)
    assert 0.0 <= lens_focus <= 1.0

    # Read the generated overlay file and verify dimensions match the eye crop exactly
    saved_path = os.path.join(app_module.STATIC_FOLDER, "test_gradcam_valid.jpg")
    assert os.path.exists(saved_path)
    overlay = cv2.imread(saved_path)
    assert overlay.shape == eye_img.shape

# 2. Prediction surviving Grad-CAM failure
def test_prediction_survives_gradcam_failure(client, monkeypatch):
    """If Grad-CAM generation raises an exception or returns None, prediction must still succeed."""
    monkeypatch.setattr(app_module, "generate_gradcam", lambda *args, **kwargs: (None, 0.0))
    with open("dataset_cropped/normal/image_51.png", "rb") as f:
        img_bytes = f.read()

    res = client.post("/predict?gradcam=1", data={"file": (io.BytesIO(img_bytes), "test.png")}, content_type="multipart/form-data")
    assert res.status_code == 200
    data = res.get_json()
    assert data["heatmap"] is None
    assert data["heatmap_available"] is False
    assert data["verdict"] in ("normal", "cataract", "inconclusive")
    assert "confidence" in data

# 3. Invalid, corrupt, and unsupported uploads
def test_predict_upload_rejections(client):
    """Endpoints must reject missing, unsupported, and corrupted files with appropriate HTTP codes."""
    # Missing file
    res = client.post("/predict", data={}, content_type="multipart/form-data")
    assert res.status_code == 400
    assert res.get_json()["code"] == "MISSING_IMAGE"

    # Unsupported format
    res = client.post("/predict", data={"file": (io.BytesIO(b"fake txt"), "file.txt")}, content_type="multipart/form-data")
    assert res.status_code == 415
    assert res.get_json()["code"] == "UNSUPPORTED_FORMAT"

    # Corrupted image bytes with valid extension
    res = client.post("/predict", data={"file": (io.BytesIO(b"corrupt header only"), "file.jpg")}, content_type="multipart/form-data")
    assert res.status_code == 400
    assert res.get_json()["code"] == "CORRUPTED_IMAGE"

# 4. Blur and resolution validation
def test_blur_and_low_resolution_rejections(client):
    """Images too blurry or under 100x100 must be rejected with HTTP 422."""
    # Under 100x100
    tiny = np.zeros((80, 80, 3), dtype=np.uint8)
    _, tiny_bytes = cv2.imencode(".png", tiny)
    res = client.post("/predict", data={"file": (io.BytesIO(tiny_bytes.tobytes()), "tiny.png")}, content_type="multipart/form-data")
    assert res.status_code == 422
    assert res.get_json()["code"] in ("LOW_RESOLUTION", "RESOLUTION_TOO_LOW")

    # Heavily blurred
    sharp = cv2.imread("dataset_cropped/normal/image_51.png")
    blurry = cv2.GaussianBlur(sharp, (31, 31), 10.0)
    _, blur_bytes = cv2.imencode(".png", blurry)
    res = client.post("/predict", data={"file": (io.BytesIO(blur_bytes.tobytes()), "blur.png")}, content_type="multipart/form-data")
    assert res.status_code == 422
    assert res.get_json()["code"] in ("IMAGE_BLURRY", "CROP_BLURRY")

# 5. Non-eye rejection
def test_non_eye_scene_rejection(client):
    """Sharp non-eye images must be rejected with HTTP 422 NOT_AN_EYE."""
    sharp_non_eye = np.zeros((300, 300, 3), dtype=np.uint8)
    for i in range(0, 300, 20):
        cv2.line(sharp_non_eye, (0, i), (300, i), (255, 255, 255), 2)
    _, grid_bytes = cv2.imencode(".png", sharp_non_eye)
    res = client.post("/predict", data={"file": (io.BytesIO(grid_bytes.tobytes()), "grid.png")}, content_type="multipart/form-data")
    assert res.status_code == 422
    data = res.get_json()
    assert data["code"] == "NOT_AN_EYE"
    assert data["eye_detected"] is False

    # A completely blank image is caught by initial blur/flatness check
    blank = np.full((320, 320, 3), 128, dtype=np.uint8)
    _, blank_bytes = cv2.imencode(".png", blank)
    res_b = client.post("/predict", data={"file": (io.BytesIO(blank_bytes.tobytes()), "blank.png")}, content_type="multipart/form-data")
    assert res_b.status_code == 422
    assert res_b.get_json()["code"] == "IMAGE_BLURRY"

# 6. Manual crop coordinate handling
def test_manual_crop_coordinates_override(client):
    """Providing manual crop coordinates should bypass auto detection and use user-selected region."""
    img = cv2.imread("dataset_cropped/cataract/image_100.png")
    h, w = img.shape[:2]
    _, img_bytes = cv2.imencode(".png", img)

    form_data = {
        "file": (io.BytesIO(img_bytes.tobytes()), "eye.png"),
        "crop_x": "10",
        "crop_y": "10",
        "crop_w": str(w - 20),
        "crop_h": str(h - 20)
    }
    res = client.post("/predict?gradcam=0", data=form_data, content_type="multipart/form-data")
    assert res.status_code == 200
    data = res.get_json()
    assert data["detection_method"] == "manual_crop"
    assert data["crop_bbox"][0] == 10
    assert data["crop_bbox"][1] == 10

# 7. Consecutive scans and state isolation
def test_consecutive_scans_and_database_persistence(client):
    """Consecutive scans must generate distinct scan IDs and correctly persist to database."""
    with open("dataset_cropped/cataract/image_100.png", "rb") as f1:
        bytes1 = f1.read()
    with open("dataset_cropped/normal/image_51.png", "rb") as f2:
        bytes2 = f2.read()

    res1 = client.post("/predict?gradcam=0", data={"file": (io.BytesIO(bytes1), "s1.png"), "patient_id": "PAT-TEST-1"}, content_type="multipart/form-data")
    assert res1.status_code == 200
    id1 = res1.get_json()["scan_id"]

    res2 = client.post("/predict?gradcam=0", data={"file": (io.BytesIO(bytes2), "s2.png"), "patient_id": "PAT-TEST-2"}, content_type="multipart/form-data")
    assert res2.status_code == 200
    id2 = res2.get_json()["scan_id"]

    assert id1 != id2

    # Check history endpoint contains both
    res_hist = client.get("/api/patients")
    assert res_hist.status_code == 200
    hist = res_hist.get_json()
    ids_in_hist = [r.get("scan_id") for r in hist]
    assert id1 in ids_in_hist
    assert id2 in ids_in_hist

# 8. Hospital API success and failure states
def test_hospitals_api_states(client):
    """Hospitals API must validate coordinates and handle both geolocated queries and fallbacks."""
    # Invalid coordinates
    res_inv = client.get("/api/hospitals?lat=999&lng=999")
    assert res_inv.status_code == 400

    # Missing coordinates defaults to location search
    res_loc = client.get("/api/hospitals?location=Chennai")
    assert res_loc.status_code == 200
    data_loc = res_loc.get_json()
    assert "maps_url" in data_loc

    # Valid coordinates in Madurai (cached or fallback)
    res_mad = client.get("/api/hospitals?lat=9.9252&lng=78.1198")
    assert res_mad.status_code == 200
    data_mad = res_mad.get_json()
    assert "hospitals" in data_mad
    assert "count" in data_mad
