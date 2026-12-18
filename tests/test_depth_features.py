import io
import json
import pytest
import cv2
import numpy as np
from backend.app import (
    app, init_db, get_db,
    compute_mc_dropout_uncertainty,
    compute_uncertainty_tta,
    calculate_lens_focus,
    cleanup_expired_scans,
    IRIS_CROP_SCALE,
    LOW_THRESHOLD, HIGH_THRESHOLD
)

@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        with app.app_context():
            init_db()
        yield client

# 1. Symptom Score Independence
def test_symptom_score_does_not_alter_ai_verdict(client):
    """
    CRITICAL HEALTH-TECH SAFETY AUDIT:
    Proves that clinical symptom checklist scores (0 to 6) are stored for longitudinal history
    but DO NOT contaminate or alter the convolutional neural network probability or diagnostic verdict.
    """
    # Create valid synthetic image buffer
    import cv2
    img = np.full((224, 224, 3), 180, dtype=np.uint8)
    # Draw eye iris
    cv2.circle(img, (112, 112), 40, (50, 40, 30), -1)
    cv2.circle(img, (112, 112), 15, (10, 10, 10), -1)
    _, encoded = cv2.imencode(".png", img)
    img_bytes = encoded.tobytes()

    scores_tested = [0, 3, 6]
    results = []

    for score in scores_tested:
        data = {
            "file": (io.BytesIO(img_bytes), "test_eye.png"),
            "symptom_score": str(score),
            "patient_id": f"PAT-TEST-{score}"
        }
        res = client.post("/predict", data=data, content_type="multipart/form-data")
        assert res.status_code == 200
        json_data = res.get_json()
        assert json_data["symptom_score"] == score
        results.append({
            "score": score,
            "raw_score": json_data["raw_score"],
            "calibrated_score": json_data["calibrated_score"],
            "verdict": json_data["verdict"],
            "diagnosis": json_data["diagnosis"]
        })

    # AI probability and verdict must be identical across all symptom scores
    assert results[0]["calibrated_score"] == pytest.approx(results[1]["calibrated_score"], rel=1e-3)
    assert results[1]["calibrated_score"] == pytest.approx(results[2]["calibrated_score"], rel=1e-3)
    assert results[0]["verdict"] == results[1]["verdict"] == results[2]["verdict"]
    assert results[0]["diagnosis"] == results[1]["diagnosis"] == results[2]["diagnosis"]

# 2. Monte Carlo Dropout Epistemic Uncertainty
def test_mc_dropout_epistemic_uncertainty_contract():
    arr = np.random.uniform(0.0, 1.0, (1, 224, 224, 3)).astype(np.float32)
    mc_mean, mc_std, mc_level, mc_desc = compute_mc_dropout_uncertainty(arr, num_passes=4)
    assert 0.0 <= mc_mean <= 1.0
    assert mc_std >= 0.0
    assert mc_level in ("Low", "Moderate", "High")
    assert "Epistemic" in mc_desc

# 3. Prediction Stability Under Augmentation
def test_prediction_stability_under_augmentation_contract():
    arr = np.random.uniform(0.0, 255.0, (1, 224, 224, 3)).astype(np.float32)
    u_score, level, std_val, desc = compute_uncertainty_tta(arr, base_score=0.5)
    assert std_val >= 0.0
    assert level in ("Low", "Moderate", "High")
    assert "stability" in desc.lower()

# 4. Hospital Locator Coordinate Validation
def test_hospitals_invalid_coordinates(client):
    res = client.get("/api/hospitals?lat=invalid&lng=78.11")
    assert res.status_code == 400
    res_out = client.get("/api/hospitals?lat=95.0&lng=78.11")
    assert res_out.status_code == 400

# 5. Hospital Locator Offline Fallback Label
def test_hospitals_offline_fallback_label(client):
    # Query with lat/lng in Madurai
    res = client.get("/api/hospitals?lat=9.9252&lng=78.1198")
    assert res.status_code == 200
    data = res.get_json()
    assert "hospitals" in data
    assert "source" in data
    assert len(data["hospitals"]) > 0

# 6. Patient Profile CRUD - PUT Update
def test_patient_update_put(client):
    # Create patient
    p_data = {"name": "Original Name", "age": 45, "gender": "Female", "contact": "9998887770"}
    res_create = client.post("/api/patient", json=p_data)
    assert res_create.status_code == 201
    p_id = res_create.get_json()["patient_id"]

    # Update patient
    update_data = {"name": "Updated Name", "age": 46, "medical_notes": "Hypertension reported"}
    res_update = client.put(f"/api/patient/{p_id}", json=update_data)
    assert res_update.status_code == 200
    assert res_update.get_json()["updated"] is True

    # Verify update
    res_get = client.get(f"/api/patient/{p_id}")
    assert res_get.status_code == 200
    p = res_get.get_json()["patient"]
    assert p["name"] == "Updated Name"
    assert p["age"] == 46
    assert p["medical_notes"] == "Hypertension reported"

# 7. Patient Profile CRUD - Update Nonexistent (404)
def test_patient_update_not_found(client):
    res = client.put("/api/patient/NONEXISTENT_999", json={"name": "Ghost"})
    assert res.status_code == 404

# 8. Patient Profile CRUD - DELETE
def test_patient_delete(client):
    res_create = client.post("/api/patient", json={"name": "Delete Me", "age": 50})
    p_id = res_create.get_json()["patient_id"]

    res_del = client.delete(f"/api/patient/{p_id}")
    assert res_del.status_code == 200
    assert res_del.get_json()["deleted"] is True

    res_get = client.get(f"/api/patient/{p_id}")
    assert res_get.status_code == 404

# 9. Scan Deletion - DELETE /api/scan/<id>
def test_scan_delete(client):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO patient_scans (scan_id, timestamp, diagnosis, status, confidence, is_normal, quality_status) "
            "VALUES ('scan_test_delete', '2026-10-21T10:00:00', 'Normal Finding', 'Clear Finding', 0.95, 1, 'Good')"
        )

    res_del = client.delete("/api/scan/scan_test_delete")
    assert res_del.status_code == 200
    assert res_del.get_json()["deleted"] is True

    res_del2 = client.delete("/api/scan/scan_test_delete")
    assert res_del2.status_code == 404

# 10. Compare Scans - GET /api/scans/compare
def test_compare_scans(client):
    with get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO patient_scans (scan_id, timestamp, diagnosis, status, confidence, is_normal, quality_status) "
            "VALUES ('cmp_scan_1', '2026-01-01T10:00:00', 'Normal Finding', 'Clear Finding', 0.92, 1, 'Good')"
        )
        conn.execute(
            "INSERT OR REPLACE INTO patient_scans (scan_id, timestamp, diagnosis, status, confidence, is_normal, quality_status) "
            "VALUES ('cmp_scan_2', '2026-06-01T10:00:00', 'Cataract Detected', 'Abnormal Finding', 0.88, 0, 'Good')"
        )

    res = client.get("/api/scans/compare?scan_a=cmp_scan_1&scan_b=cmp_scan_2")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "success"
    assert data["status_changed"] is True
    assert "confidence_diff" in data

def test_compare_scans_missing_args(client):
    res = client.get("/api/scans/compare?scan_a=cmp_scan_1")
    assert res.status_code == 400

def test_compare_scans_not_found(client):
    res = client.get("/api/scans/compare?scan_a=cmp_scan_1&scan_b=MISSING")
    assert res.status_code == 404

# 11. History CSV Export
def test_history_csv_export(client):
    res = client.get("/api/history/export.csv")
    assert res.status_code == 200
    assert "text/csv" in res.headers["Content-Type"]
    csv_text = res.get_data(as_text=True)
    assert "Scan ID,Patient ID,Timestamp,Diagnosis" in csv_text

# 12. Image Retention Cleanup Function
def test_cleanup_expired_scans():
    count = cleanup_expired_scans()
    assert isinstance(count, int)
    assert count >= 0

# 13. Security Headers Contract
def test_security_headers_contract(client):
    res = client.get("/api/health")
    assert res.headers.get("X-Content-Type-Options") == "nosniff"
    assert res.headers.get("X-Frame-Options") == "SAMEORIGIN"
    assert "Content-Security-Policy" in res.headers
    # X-XSS-Protection must be dropped in modern CSP standard
    assert "X-XSS-Protection" not in res.headers

# 14. Max Content Length (10MB)
def test_max_content_length():
    assert app.config["MAX_CONTENT_LENGTH"] == 10 * 1024 * 1024

# 15. Session Cookie Security Settings
def test_session_cookie_security():
    assert app.config["SESSION_COOKIE_SAMESITE"] == "Lax"
    assert app.config["SESSION_COOKIE_HTTPONLY"] is True

# 16. Authentication Login Flow
def test_auth_login_invalid(client):
    res = client.post("/api/auth/login", json={"username": "unknown_user", "password": "wrongpassword"})
    assert res.status_code == 401

def test_auth_login_demo_mode(client):
    res = client.post("/api/auth/login", json={})
    assert res.status_code == 200
    data = res.get_json()
    assert data["role"] == "clinician"

# 17. Three-Outcome Threshold Policy Sanity
def test_three_outcome_policy_sanity():
    assert 0.10 <= LOW_THRESHOLD < HIGH_THRESHOLD <= 0.60
    assert HIGH_THRESHOLD - LOW_THRESHOLD > 0.10

# 18. Lens Focus Calculation
def test_calculate_lens_focus():
    blank = np.zeros((100, 100), dtype=np.float32)
    assert calculate_lens_focus(blank) == 0.0

    center_hot = np.zeros((100, 100), dtype=np.float32)
    cv2.circle(center_hot, (50, 50), 20, 1.0, -1)
    focus = calculate_lens_focus(center_hot)
    assert focus > 0.80

# 19. Iris Crop Scale Setting
def test_iris_crop_scale():
    assert IRIS_CROP_SCALE >= 2.5

# 20. Model Lab Endpoints
def test_model_lab_endpoints(client):
    for ep in ["/api/model-lab/comparison", "/api/model-lab/decision", "/api/model-lab/cam"]:
        res = client.get(ep)
        assert res.status_code in (200, 404)

# 21. API Docs Complete Endpoints
def test_api_docs_endpoints(client):
    res = client.get("/api/docs")
    assert res.status_code == 200
    data = res.get_json()
    assert len(data["endpoints"]) >= 10
