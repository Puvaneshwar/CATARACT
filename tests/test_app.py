import io
import json
import sqlite3
import numpy as np
import cv2
import pytest

import backend.app as app_module


class MockModel:
    """Mock TensorFlow model returning predetermined probability."""
    def __init__(self, score=0.85):
        self.score = score

    def predict(self, x, verbose=0):
        return np.array([[self.score]], dtype=np.float32)


# ==============================================================================
# 1. VERIFIED CLASS MAPPING AND PROBABILITY INTERPRETATION
# ==============================================================================
def test_class_mapping_and_positive_class():
    assert app_module.MODEL_POSITIVE_CLASS == "cataract"


# ==============================================================================
# 2. PROBABILITY CALIBRATION & FALLBACK HANDLING
# ==============================================================================
def test_calibration_log_odds_math(monkeypatch):
    # Mock calibration with coef=1.0 and intercept=0.0 (identity in logit space)
    monkeypatch.setattr(app_module, "load_calibration", lambda: (1.0, 0.0, 0.5))
    calib, thresh = app_module.calibrate_probability(0.7)
    assert thresh == 0.5
    assert pytest.approx(calib, rel=1e-4) == 0.7

    # Mock custom scale & shift
    monkeypatch.setattr(app_module, "load_calibration", lambda: (2.0, 0.5, 0.45))
    calib2, thresh2 = app_module.calibrate_probability(0.6)
    # raw logit = log(0.6 / 0.4) = 0.405465
    # scaled = 2.0 * 0.405465 + 0.5 = 1.31093
    # sigmoid(1.31093) = 0.78768
    expected = 1.0 / (1.0 + np.exp(-(2.0 * np.log(0.6 / 0.4) + 0.5)))
    assert pytest.approx(calib2, rel=1e-4) == expected
    assert thresh2 == 0.45


def test_calibration_fallback_when_file_unavailable(monkeypatch):
    monkeypatch.setattr(app_module, "load_calibration", lambda: None)
    calib, thresh = app_module.calibrate_probability(0.65)
    assert calib == 0.65
    assert thresh == 0.5


# ==============================================================================
# 3. THRESHOLD-BASED DIAGNOSIS & CASES ON BOTH SIDES OF THRESHOLD
# 4. CONFIDENCE CORRESPONDING TO PREDICTED CLASS
# ==============================================================================
def test_threshold_based_diagnosis_cataract_and_normal(monkeypatch):
    monkeypatch.setattr(app_module, "load_calibration", lambda: (1.0, 0.0, 0.5))

    # Above threshold: Cataract
    score_cataract = 0.85
    p_cat, thresh = app_module.calibrate_probability(score_cataract)
    is_cat = p_cat >= thresh
    conf_cat = p_cat if is_cat else 1.0 - p_cat
    assert is_cat is True
    assert pytest.approx(conf_cat, rel=1e-4) == 0.85

    # Below threshold: Normal
    score_normal = 0.15
    p_norm_cat, thresh = app_module.calibrate_probability(score_normal)
    is_cat_norm = p_norm_cat >= thresh
    conf_norm = p_norm_cat if is_cat_norm else 1.0 - p_norm_cat
    assert is_cat_norm is False
    # Displayed confidence must be for Normal: 1 - 0.15 = 0.85
    assert pytest.approx(conf_norm, rel=1e-4) == 0.85


# ==============================================================================
# 5. CASES ON BOTH SIDES TESTED THROUGH PREDICT ROUTE
# ==============================================================================
def test_predict_both_sides_of_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    monkeypatch.setattr(app_module, "load_calibration", lambda: (1.0, 0.0, 0.5))
    monkeypatch.setattr(app_module, "generate_gradcam", lambda *args, **kwargs: "/static/test_cam.jpg")

    # Mock eye detection to always return a valid crop
    dummy_crop = np.full((120, 120, 3), 128, dtype=np.uint8)
    monkeypatch.setattr(app_module, "check_image_quality", lambda img, threshold=60: (100.0, True, "Good image quality"))
    monkeypatch.setattr(app_module, "detect_eye_crop", lambda img: (dummy_crop, [10, 10, 100, 100], "mock_crop"))

    client = app_module.app.test_client()

    # Case A: Cataract
    monkeypatch.setattr(app_module, "model", MockModel(score=0.90))
    _, encoded = cv2.imencode(".jpg", dummy_crop)
    res_cat = client.post(
        "/predict",
        data={"file": (io.BytesIO(encoded.tobytes()), "cataract.jpg")},
        content_type="multipart/form-data",
    )
    assert res_cat.status_code == 200
    json_cat = res_cat.get_json()
    assert json_cat["diagnosis"] == "Cataract Detected"
    assert json_cat["status"] == "Abnormal Finding"
    assert json_cat["is_normal"] is False
    assert json_cat["is_cataract"] is True
    assert pytest.approx(json_cat["confidence"], rel=1e-3) == 0.90

    # Case B: Normal
    monkeypatch.setattr(app_module, "model", MockModel(score=0.10))
    res_norm = client.post(
        "/predict",
        data={"file": (io.BytesIO(encoded.tobytes()), "normal.jpg")},
        content_type="multipart/form-data",
    )
    assert res_norm.status_code == 200
    json_norm = res_norm.get_json()
    assert json_norm["diagnosis"] == "Normal Finding"
    assert json_norm["status"] == "Clear Finding"
    assert json_norm["is_normal"] is True
    assert json_norm["is_cataract"] is False
    assert pytest.approx(json_norm["confidence"], rel=1e-3) == 0.90  # 1 - 0.10


# ==============================================================================
# 6. INVALID, CORRUPTED, OVERSIZED, AND MISSING IMAGE HANDLING
# ==============================================================================
def test_missing_upload_is_rejected():
    client = app_module.app.test_client()
    original_model = app_module.model
    app_module.model = object()
    try:
        response = client.post("/predict")
    finally:
        app_module.model = original_model

    assert response.status_code == 400
    assert response.get_json()["error"] == "Please select an image to analyze."


def test_predict_rejects_corrupt_image():
    client = app_module.app.test_client()
    original_model = app_module.model
    app_module.model = object()
    try:
        response = client.post(
            "/predict",
            data={"file": (io.BytesIO(b"not an image"), "sample.jpg")},
            content_type="multipart/form-data",
        )
    finally:
        app_module.model = original_model

    assert response.status_code == 400
    assert "corrupted" in response.get_json()["error"].lower()


def test_predict_rejects_unsupported_extension():
    client = app_module.app.test_client()
    original_model = app_module.model
    app_module.model = object()
    try:
        response = client.post(
            "/predict",
            data={"file": (io.BytesIO(b"dummy data"), "test.txt")},
            content_type="multipart/form-data",
        )
    finally:
        app_module.model = original_model

    assert response.status_code == 415
    assert "unsupported" in response.get_json()["error"].lower()


def test_quality_rejects_small_images():
    image = np.zeros((99, 100, 3), dtype=np.uint8)
    score, valid, message = app_module.check_image_quality(image)
    assert score == 0.0
    assert valid is False
    assert "resolution" in message.lower()


def test_quality_rejects_blurry_images():
    # A completely flat gray image has near zero Laplacian variance
    image = np.full((150, 150, 3), 128, dtype=np.uint8)
    score, valid, message = app_module.check_image_quality(image, threshold=60)
    assert score == 0.0
    assert valid is False
    assert "blurry" in message.lower()


# ==============================================================================
# 7. EYE DETECTION PRESERVED
# ==============================================================================
def test_closeup_detection_returns_bounded_eye_crop():
    image = cv2.imread("backend/static/scan_624a1625d95e4f648af2bddd2a028a5f.jpg")
    crop, bbox, method = app_module.detect_eye_crop(image)

    assert method == "closeup_hough"
    assert crop is not None
    assert bbox is not None
    x, y, width, height = bbox
    assert (x, y) != (0, 0) or (width, height) != (image.shape[1], image.shape[0])
    assert crop.shape[:2] == (height, width)
    assert x >= 0 and y >= 0
    assert x + width <= image.shape[1]
    assert y + height <= image.shape[0]


# ==============================================================================
# 8. PREDICTION RESPONSE STRUCTURE & GRAD-CAM FAILURE HANDLING
# ==============================================================================
def test_gradcam_failure_does_not_crash_prediction(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    monkeypatch.setattr(app_module, "load_calibration", lambda: (1.0, 0.0, 0.5))
    monkeypatch.setattr(app_module, "generate_gradcam", lambda *args, **kwargs: None)

    dummy_crop = np.full((120, 120, 3), 128, dtype=np.uint8)
    monkeypatch.setattr(app_module, "check_image_quality", lambda img, threshold=60: (100.0, True, "Good"))
    monkeypatch.setattr(app_module, "detect_eye_crop", lambda img: (dummy_crop, [10, 10, 100, 100], "mock_crop"))
    monkeypatch.setattr(app_module, "model", MockModel(score=0.88))

    client = app_module.app.test_client()
    _, encoded = cv2.imencode(".jpg", dummy_crop)
    res = client.post(
        "/predict",
        data={"file": (io.BytesIO(encoded.tobytes()), "eye.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["heatmap"] is None
    assert data["heatmap_available"] is False
    assert data["diagnosis"] == "Cataract Detected"


# ==============================================================================
# 9. DATABASE PERSISTENCE, RETRIEVAL & SETTINGS
# ==============================================================================
def test_settings_validate_boolean_and_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    client = app_module.app.test_client()

    invalid = client.post("/api/settings", json={"auto_save": "false"})
    assert invalid.status_code == 400

    updated = client.post("/api/settings", json={"auto_save": False})
    assert updated.status_code == 200
    assert updated.get_json()["auto_save"] is False
    assert client.get("/api/settings").get_json()["auto_save"] is False


def test_database_persistence_and_analytics(tmp_path, monkeypatch):
    db_file = str(tmp_path / "scans.db")
    monkeypatch.setattr(app_module, "DATABASE_PATH", db_file)
    app_module.init_db()

    # Save a cataract scan and a normal scan
    scan1 = {
        "diagnosis": "Cataract Detected",
        "status": "Abnormal Finding",
        "confidence": 0.92,
        "is_normal": False,
        "quality_status": "Good image quality"
    }
    scan2 = {
        "diagnosis": "Normal Finding",
        "status": "Clear Finding",
        "confidence": 0.88,
        "is_normal": True,
        "quality_status": "Good image quality"
    }
    app_module.save_scan(scan1)
    app_module.save_scan(scan2)

    client = app_module.app.test_client()

    # Test /api/patients
    res_pts = client.get("/api/patients")
    assert res_pts.status_code == 200
    pts = res_pts.get_json()
    assert len(pts) == 2
    assert {p["status"] for p in pts} == {"Abnormal Finding", "Clear Finding"}

    # Test /api/analytics
    res_an = client.get("/api/analytics")
    assert res_an.status_code == 200
    an = res_an.get_json()
    assert an["total"] == 2
    assert an["normal_pct"] == 50.0
    assert an["abnormal_pct"] == 50.0
    assert pytest.approx(an["avg_confidence"], rel=1e-3) == 90.0


# ==============================================================================
# 10. REGRESSION TEST: PREVENT PREVIOUS ALL-NORMAL FAILURE
# ==============================================================================
def test_regression_no_all_normal_prediction():
    """
    Ensure that a high cataract probability (e.g., 0.95) is NOT turned into Normal
    by an erroneous calibration or reversed positive class mapping.
    """
    calibrated, threshold = app_module.calibrate_probability(0.95)
    assert calibrated >= threshold
    is_normal = calibrated < threshold
    assert is_normal is False


# ==============================================================================
# 11. NLP FEEDBACK MODULE & TEXTBLOB SENTIMENT ANALYSIS
# ==============================================================================
def test_feedback_positive_sentiment(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    client = app_module.app.test_client()

    res = client.post(
        "/api/feedback",
        json={"comment": "The cataract detection was exceptionally fast, accurate, and wonderful!"}
    )
    assert res.status_code == 201
    data = res.get_json()
    assert data["status"] == "success"
    assert data["sentiment"] == "Positive"
    assert data["polarity"] > 0.1
    assert "feedback_id" in data


def test_feedback_negative_sentiment(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    client = app_module.app.test_client()

    res = client.post(
        "/api/feedback",
        json={"comment": "The scan result was completely horrible, useless, and totally terrible."}
    )
    assert res.status_code == 201
    data = res.get_json()
    assert data["status"] == "success"
    assert data["sentiment"] == "Negative"
    assert data["polarity"] < -0.1


def test_feedback_neutral_sentiment(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    client = app_module.app.test_client()

    res = client.post(
        "/api/feedback",
        json={"comment": "The retinal scan image was processed at 10 AM on Monday."}
    )
    assert res.status_code == 201
    data = res.get_json()
    assert data["status"] == "success"
    assert data["sentiment"] == "Neutral"
    assert -0.1 <= data["polarity"] <= 0.1


def test_feedback_validation_rejections(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    client = app_module.app.test_client()

    # 1. Non-JSON body
    res_non_json = client.post("/api/feedback", data="not json", content_type="text/plain")
    assert res_non_json.status_code == 400

    # 2. Missing 'comment' field
    res_missing = client.post("/api/feedback", json={"wrong_key": "some text"})
    assert res_missing.status_code == 400
    assert "Missing required 'comment' field" in res_missing.get_json()["error"]

    # 3. Empty comment
    res_empty = client.post("/api/feedback", json={"comment": ""})
    assert res_empty.status_code == 400
    assert "cannot be empty" in res_empty.get_json()["error"].lower()

    # 4. Whitespace-only comment
    res_whitespace = client.post("/api/feedback", json={"comment": "     \n\t  "})
    assert res_whitespace.status_code == 400

    # 5. Non-string comment
    res_non_string = client.post("/api/feedback", json={"comment": 12345})
    assert res_non_string.status_code == 400

    # 6. Overly long comment (> 1000 chars)
    res_long = client.post("/api/feedback", json={"comment": "a" * 1001})
    assert res_long.status_code == 400
    assert "exceeds maximum length" in res_long.get_json()["error"].lower()


def test_feedback_sqlite_persistence_and_get(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    client = app_module.app.test_client()

    # Submit two feedback entries
    client.post("/api/feedback", json={"comment": "Excellent diagnostic support."})
    client.post("/api/feedback", json={"comment": "Needs improved camera calibration."})

    res_get = client.get("/api/feedback")
    assert res_get.status_code == 200
    entries = res_get.get_json()
    assert len(entries) == 2
    assert entries[0]["comment"] == "Needs improved camera calibration."
    assert "sentiment" in entries[0]
    assert "polarity" in entries[0]
    assert "subjectivity" in entries[0]


# ==============================================================================
# 12. HOSPITAL DISCOVERY ENDPOINT & CROP_DATASET PORTABILITY
# ==============================================================================
def test_hospital_discovery_endpoint():
    client = app_module.app.test_client()

    # Text location
    res_loc = client.get("/api/hospitals?location=Chennai")
    assert res_loc.status_code == 200
    data_loc = res_loc.get_json()
    assert "Chennai" in data_loc["query"]
    assert "embed_url" in data_loc
    assert "maps_url" in data_loc

    # GPS coordinates
    res_gps = client.get("/api/hospitals?lat=13.0827&lng=80.2707")
    assert res_gps.status_code == 200
    data_gps = res_gps.get_json()
    assert "13.0827,80.2707" in data_gps["query"]


def test_crop_dataset_portable_paths():
    import crop_dataset
    assert hasattr(crop_dataset, "DEFAULT_INPUT_DIR")
    assert hasattr(crop_dataset, "DEFAULT_OUTPUT_DIR")
    assert crop_dataset.DEFAULT_INPUT_DIR.name == "dataset"
    assert crop_dataset.DEFAULT_OUTPUT_DIR.name == "dataset_cropped"


# ==============================================================================
# 13. BLUR THRESHOLD, MACRO EYE DETECTION, AND PIPELINE OPTIMIZATION
# ==============================================================================
def test_blur_threshold_passes_smooth_cataract_and_rejects_heavy_blur():
    # 1. Clean real cataract scan with lower edge gradients (previously rejected by threshold=60)
    clean_img = cv2.imread("dataset_cropped/cataract/image_148.png")
    assert clean_img is not None
    score, is_clear, msg = app_module.check_image_quality(clean_img)
    assert is_clear is True
    assert 15.0 <= score < 60.0

    # 2. Genuinely blurred image (Gaussian blur 15x15, sigma=4)
    blurred = cv2.GaussianBlur(clean_img, (15, 15), 4.0)
    b_score, b_clear, b_msg = app_module.check_image_quality(blurred)
    assert b_clear is False
    assert b_score < 15.0
    assert "blurry" in b_msg.lower()


def test_detect_eye_crop_direct_macro_eye_fallback():
    # A valid macro eye image without face context (e.g. 200x200 with texture)
    np.random.seed(42)
    base = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.circle(base, (100, 100), 50, (200, 200, 200), -1)
    cv2.circle(base, (100, 100), 20, (50, 50, 50), -1)
    noise = np.random.randint(0, 20, (200, 200, 3), dtype=np.uint8)
    macro_img = cv2.add(base, noise)

    crop, bbox, method = app_module.detect_eye_crop(macro_img)
    assert crop is not None
    assert method in ("closeup_hough", "direct_macro_eye", "cascade")
    assert bbox[2] >= 100 and bbox[3] >= 100


def test_predict_returns_execution_time(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    monkeypatch.setattr(app_module, "load_calibration", lambda: (1.0, 0.0, 0.5))
    monkeypatch.setattr(app_module, "generate_gradcam", lambda *args, **kwargs: "/static/test_cam.jpg")

    dummy_crop = np.full((120, 120, 3), 128, dtype=np.uint8)
    monkeypatch.setattr(app_module, "check_image_quality", lambda img, threshold=15.0: (100.0, True, "Good"))
    monkeypatch.setattr(app_module, "detect_eye_crop", lambda img: (dummy_crop, [10, 10, 100, 100], "direct_macro_eye"))
    monkeypatch.setattr(app_module, "model", MockModel(score=0.88))

    client = app_module.app.test_client()
    _, encoded = cv2.imencode(".jpg", dummy_crop)
    res = client.post(
        "/predict",
        data={"file": (io.BytesIO(encoded.tobytes()), "eye.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert "execution_time_ms" in data
    assert isinstance(data["execution_time_ms"], (int, float))
    assert data["execution_time_ms"] >= 0


# ==============================================================================
# 14. HEALTH, GRAD-CAM API, MANUAL CROP, FEEDBACK SUMMARY & HOSPITALS
# ==============================================================================
def test_api_health_endpoint():
    client = app_module.app.test_client()
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert "model_loaded" in data
    assert "warmed_up" in data
    assert data["version"] == "2.0.0"


def test_predict_fast_mode_without_gradcam(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    monkeypatch.setattr(app_module, "load_calibration", lambda: (1.0, 0.0, 0.5))

    dummy_crop = np.full((120, 120, 3), 128, dtype=np.uint8)
    monkeypatch.setattr(app_module, "check_image_quality", lambda img, threshold=12.0: (100.0, True, "Good"))
    monkeypatch.setattr(app_module, "detect_eye_crop", lambda img: (dummy_crop, [10, 10, 100, 100], "mock_crop"))
    monkeypatch.setattr(app_module, "model", MockModel(score=0.88))

    client = app_module.app.test_client()
    _, encoded = cv2.imencode(".jpg", dummy_crop)
    res = client.post(
        "/predict?gradcam=0",
        data={"file": (io.BytesIO(encoded.tobytes()), "eye.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["heatmap"] is None
    assert data["heatmap_available"] is False
    assert "gradcam_url" in data
    assert "timings_ms" in data


def test_predict_manual_crop_coordinates(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    monkeypatch.setattr(app_module, "load_calibration", lambda: (1.0, 0.0, 0.5))
    monkeypatch.setattr(app_module, "generate_gradcam", lambda *args, **kwargs: "/static/test_cam.jpg")
    monkeypatch.setattr(app_module, "check_image_quality", lambda img, threshold=12.0: (100.0, True, "Good"))
    monkeypatch.setattr(app_module, "model", MockModel(score=0.20))

    img = np.full((300, 300, 3), 128, dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", img)

    client = app_module.app.test_client()
    res = client.post(
        "/predict",
        data={
            "file": (io.BytesIO(encoded.tobytes()), "eye.jpg"),
            "crop_x": "50",
            "crop_y": "50",
            "crop_w": "120",
            "crop_h": "120",
            "gradcam": "0"
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["detection_method"] == "manual_crop"
    assert data["crop_bbox"] == [50, 50, 120, 120]
    assert data["needs_manual_crop"] is False
    assert data["crop_confidence"] == 1.0


def test_feedback_summary_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    client = app_module.app.test_client()

    # Empty initially
    res0 = client.get("/api/feedback/summary")
    assert res0.status_code == 200
    assert res0.get_json()["total"] == 0

    # Add 1 positive, 1 negative
    client.post("/api/feedback", json={"comment": "Superb, exceptionally fast and wonderful diagnosis!"})
    client.post("/api/feedback", json={"comment": "Completely horrible and terrible experience."})

    res = client.get("/api/feedback/summary")
    assert res.status_code == 200
    data = res.get_json()
    assert data["total"] == 2
    assert data["positive"] == 1
    assert data["negative"] == 1
    assert data["neutral"] == 0
    assert isinstance(data["avg_polarity"], float)


def test_hospitals_invalid_coordinates():
    client = app_module.app.test_client()
    res = client.get("/api/hospitals?lat=abc&lng=100")
    assert res.status_code == 400
    assert res.get_json()["code"] == "INVALID_COORDINATES"

    res_out_of_bounds = client.get("/api/hospitals?lat=95&lng=100")
    assert res_out_of_bounds.status_code == 400
    assert res_out_of_bounds.get_json()["code"] == "INVALID_COORDINATES"


def test_hospitals_overpass_mocked_success(monkeypatch):
    app_module.HOSPITALS_CACHE.clear()
    mock_payload = json.dumps({
        "elements": [
            {
                "lat": 13.0850, "lon": 80.2720,
                "tags": {"name": "Aravind Eye Hospital", "healthcare": "optometrist", "addr:city": "Chennai", "phone": "044-123456"}
            },
            {
                "lat": 13.0800, "lon": 80.2700,
                "tags": {"name": "General City Hospital", "amenity": "hospital", "addr:city": "Chennai"}
            }
        ]
    }).encode("utf-8")

    class MockResponse:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return mock_payload

    monkeypatch.setattr(app_module.urllib.request, "urlopen", lambda *args, **kwargs: MockResponse())

    client = app_module.app.test_client()
    res = client.get("/api/hospitals?lat=13.0827&lng=80.2707")
    assert res.status_code == 200
    data = res.get_json()
    assert data["count"] == 2
    assert data["hospitals"][0]["name"] == "Aravind Eye Hospital"
    assert data["hospitals"][0]["is_eye"] is True
    assert "distance_km" in data["hospitals"][0]


# ==============================================================================
# 18. THREE-OUTCOME POLICY, LENS-FOCUS GATE, GEOCODE, NON-EYE REJECTION
# ==============================================================================
def test_three_outcome_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    monkeypatch.setattr(app_module, "load_calibration", lambda: (1.0, 0.0, 0.5))
    dummy_crop = np.full((120, 120, 3), 128, dtype=np.uint8)
    monkeypatch.setattr(app_module, "check_image_quality", lambda img, threshold=app_module.BLUR_THRESHOLD: (100.0, True, "Good"))
    monkeypatch.setattr(app_module, "detect_eye_crop", lambda img: (dummy_crop, [10, 10, 100, 100], "mock_crop"))
    monkeypatch.setattr(app_module, "generate_gradcam", lambda *args, **kwargs: ("/static/test.jpg", 0.50))

    client = app_module.app.test_client()
    _, encoded = cv2.imencode(".jpg", dummy_crop)

    # 1. Normal (p <= 0.22)
    monkeypatch.setattr(app_module, "model", MockModel(score=0.10))
    res_norm = client.post("/predict", data={"file": (io.BytesIO(encoded.tobytes()), "norm.jpg")}, content_type="multipart/form-data")
    assert res_norm.status_code == 200
    d_norm = res_norm.get_json()
    assert d_norm["verdict"] == "normal"
    assert d_norm["is_normal"] is True
    assert d_norm["is_cataract"] is False
    assert d_norm["is_inconclusive"] is False

    # 2. Cataract (p >= 0.446)
    monkeypatch.setattr(app_module, "model", MockModel(score=0.85))
    res_cat = client.post("/predict", data={"file": (io.BytesIO(encoded.tobytes()), "cat.jpg")}, content_type="multipart/form-data")
    assert res_cat.status_code == 200
    d_cat = res_cat.get_json()
    assert d_cat["verdict"] == "cataract"
    assert d_cat["is_cataract"] is True
    assert d_cat["is_normal"] is False
    assert d_cat["is_inconclusive"] is False

    # 3. Inconclusive band (0.22 < p < 0.446)
    monkeypatch.setattr(app_module, "model", MockModel(score=0.35))
    res_inc = client.post("/predict", data={"file": (io.BytesIO(encoded.tobytes()), "inc.jpg")}, content_type="multipart/form-data")
    assert res_inc.status_code == 200
    d_inc = res_inc.get_json()
    assert d_inc["verdict"] == "inconclusive"
    assert d_inc["is_inconclusive"] is True
    assert d_inc["is_cataract"] is False
    assert d_inc["is_normal"] is False


def test_lens_focus_gate_downgrade(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    monkeypatch.setattr(app_module, "load_calibration", lambda: (1.0, 0.0, 0.5))
    dummy_crop = np.full((120, 120, 3), 128, dtype=np.uint8)
    monkeypatch.setattr(app_module, "check_image_quality", lambda img, threshold=app_module.BLUR_THRESHOLD: (100.0, True, "Good"))
    monkeypatch.setattr(app_module, "detect_eye_crop", lambda img: (dummy_crop, [10, 10, 100, 100], "mock_crop"))
    monkeypatch.setattr(app_module, "model", MockModel(score=0.90))

    # Mock low lens focus (below LENS_FOCUS_MIN = 0.2647)
    monkeypatch.setattr(app_module, "generate_gradcam", lambda *args, **kwargs: ("/static/test_cam.jpg", 0.12))

    client = app_module.app.test_client()
    _, encoded = cv2.imencode(".jpg", dummy_crop)
    res = client.post("/predict", data={"file": (io.BytesIO(encoded.tobytes()), "eye.jpg")}, content_type="multipart/form-data")
    assert res.status_code == 200
    data = res.get_json()
    assert data["verdict"] == "inconclusive"
    assert data["is_inconclusive"] is True
    assert "outside the lens region" in data["observation"]


def test_geocode_endpoint_mocked(monkeypatch):
    app_module.GEOCODE_CACHE.clear()
    mock_nominatim = json.dumps([
        {"lat": "13.0827", "lon": "80.2707", "display_name": "Chennai, Tamil Nadu, India"}
    ]).encode("utf-8")

    class MockResponse:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return mock_nominatim

    monkeypatch.setattr(app_module.urllib.request, "urlopen", lambda *args, **kwargs: MockResponse())

    client = app_module.app.test_client()
    res = client.get("/api/geocode?q=Chennai")
    assert res.status_code == 200
    data = res.get_json()
    assert pytest.approx(data["lat"], rel=1e-3) == 13.0827
    assert pytest.approx(data["lng"], rel=1e-3) == 80.2707

    # Empty query returns 400
    res_empty = client.get("/api/geocode?q=")
    assert res_empty.status_code == 400


def test_non_eye_rejection(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATABASE_PATH", str(tmp_path / "scans.db"))
    flat_img = np.full((200, 200, 3), 180, dtype=np.uint8)
    monkeypatch.setattr(app_module, "check_image_quality", lambda img, threshold=app_module.BLUR_THRESHOLD: (50.0, True, "Good"))
    monkeypatch.setattr(app_module, "detect_eye_crop", lambda img: (None, None, "no_eye_detected"))

    client = app_module.app.test_client()
    _, encoded = cv2.imencode(".jpg", flat_img)
    res = client.post("/predict", data={"file": (io.BytesIO(encoded.tobytes()), "blank.jpg")}, content_type="multipart/form-data")
    assert res.status_code == 422
    data = res.get_json()
    assert data["code"] == "NOT_AN_EYE"
    assert "tip" in data
