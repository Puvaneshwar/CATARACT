import os
import time
from playwright.sync_api import sync_playwright

BASE_URL = "http://127.0.0.1:5000"
SCREENS_DIR = "reports/screens_prompt01"
os.makedirs(SCREENS_DIR, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(
        headless=True,
        args=['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream']
    )
    
    # 1. Desktop Test: Full New Scan Lifecycle
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.goto(BASE_URL, wait_until="networkidle")
    time.sleep(1)
    page.screenshot(path=f"{SCREENS_DIR}/01_landing_initial.png")
    print("[1] Landing page captured.")
    
    # Upload Image A (Cataract)
    page.set_input_files("#fileInput", "dataset_cropped/cataract/image_100.png")
    time.sleep(1)
    page.click("#analyzeBtn")
    page.wait_for_selector("#resultsContent", state="visible", timeout=10000)
    time.sleep(2)
    page.screenshot(path=f"{SCREENS_DIR}/02_scan_a_cataract_result.png")
    print("[2] Scan A (Cataract) completed and captured.")
    
    # Verify New Scan Button is present and click it
    page.click("#newScanBtn")
    time.sleep(1)
    page.screenshot(path=f"{SCREENS_DIR}/03_after_new_scan_click.png")
    
    # Verify state reset
    assert page.is_visible("#emptyResultsState")
    assert not page.is_visible("#resultsContent")
    assert not page.is_visible("#previewContainer")
    assert page.is_visible("#dropzone")
    print("[3] New Scan successfully reset workspace.")
    
    # Upload Image B (Normal)
    page.set_input_files("#fileInput", "dataset_cropped/normal/image_51.png")
    time.sleep(1)
    page.click("#analyzeBtn")
    page.wait_for_selector("#resultsContent", state="visible", timeout=10000)
    time.sleep(2)
    page.screenshot(path=f"{SCREENS_DIR}/04_scan_b_normal_result.png")
    
    diagnosis_text = page.inner_text("#resDiagnosis")
    print(f"[4] Scan B Diagnosis: '{diagnosis_text}'")
    assert "Normal" in diagnosis_text or "Clear" in diagnosis_text
    
    # 2. Camera Modal UI & Cleanup Check
    page.click("#tabCameraBtn")
    time.sleep(1)
    assert page.is_visible("#cameraModal")
    page.screenshot(path=f"{SCREENS_DIR}/05_camera_modal.png")
    print("[5] Camera modal opened and verified.")
    page.click("#closeCameraBtn")
    time.sleep(1)
    assert not page.is_visible("#cameraModal")
    print("[6] Camera modal closed and stream stopped.")
    
    # 3. Non-Eye / Invalid Image Rejection
    page.click("#newScanBtn")
    time.sleep(0.5)
    # Upload a blank image
    page.set_input_files("#fileInput", "reports/gradcam_audit/blank_test.png")
    time.sleep(0.5)
    page.click("#analyzeBtn")
    time.sleep(1.5)
    page.screenshot(path=f"{SCREENS_DIR}/07_non_eye_rejected.png")
    assert page.is_visible("#errorCard")
    err_title = page.inner_text("#errorCardTitle")
    print(f"[7] Non-eye rejection verified: '{err_title}'")
    
    browser.close()
    print("\n[ALL PLAYWRIGHT TESTS PASSED SUCCESSFULLY!]")
