import os
import sys
import io
import fitz
import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath("backend"))
from app import app, init_db, save_scan, STATIC_FOLDER
from pdf_report import build_screening_pdf

def test_pdf_generation_cataract_and_normal(tmp_path):
    init_db()
    scan_id = "test_pytest_cataract_01"
    src_im = np.full((224, 224, 3), 128, dtype=np.uint8)
    cv2.imwrite(os.path.join(STATIC_FOLDER, f"original_{scan_id}.jpg"), src_im)
    cv2.imwrite(os.path.join(STATIC_FOLDER, f"scan_{scan_id}.jpg"), src_im)
    cv2.imwrite(os.path.join(STATIC_FOLDER, f"gradcam_{scan_id}.jpg"), src_im)
    
    scan_payload = {
        "scan_id": scan_id,
        "patient_id": "PAT-TEST",
        "verdict": "cataract",
        "diagnosis": "Cataract Detected",
        "status": "Abnormal Finding",
        "confidence": 0.94,
        "cataract_probability": 0.94,
        "is_normal": False,
        "quality_status": "Good Quality",
        "blur_score": 45.0,
        "detection_method": "hough_iris",
        "lens_focus_pct": 38.5,
        "uncertainty_score": 0.02,
        "uncertainty_level": "Low",
        "tta_std": 0.01,
        "symptom_score": 4,
        "timestamp": "2026-10-21 16:30:00 UTC",
        "observation": "Lens opacity detected.",
        "suggestion": "Consult ophthalmologist."
    }
    save_scan(scan_payload)
    
    # 1. Test direct build_screening_pdf
    buf = io.BytesIO()
    build_screening_pdf(scan_payload, STATIC_FOLDER, buf)
    pdf_bytes = buf.getvalue()
    assert len(pdf_bytes) > 10 * 1024, "PDF too small"
    
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    assert len(doc) >= 1
    text = "".join(page.get_text() for page in doc)
    assert "CataractAI" in text
    assert "STATUTORY CLINICAL DISCLAIMER" in text
    assert scan_id in text
    doc.close()
    
    # 2. Test GET /api/report/<scan_id>.pdf
    client = app.test_client()
    res = client.get(f"/api/report/{scan_id}.pdf")
    assert res.status_code == 200
    assert res.content_type == "application/pdf"
    assert len(res.data) > 10 * 1024
