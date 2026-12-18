# CATARACT DETECTION PROJECT - COMPLETION PLAN & TECHNICAL DEBT REGISTER

**Date:** 2026-10-21  
**Project:** Automated Cataract Detection System (Semester VI Capstone)  
**Target Completion:** Final Production & Academic Handover  

---

## 1. Prioritized Issue & Risk Register

### Priority Definitions
- **P0 (Critical Blocker):** Application cannot run, crashes, or produces inverted/incorrect core inference.
- **P1 (High Priority):** Core screening, evaluation, or explainability pipeline has defects, path errors, or inconsistencies.
- **P2 (Medium Priority):** Secondary features (Hospital discovery, User feedback, API integration, UI polish) are missing or incomplete.
- **P3 (Low Priority):** Technical debt, unused legacy artifacts, documentation updates, code cleanup.

---

### Issue Inventory

| Issue ID | Priority | Affected File & Location | Description & Observed Behavior | Root Cause | Recommended Fix | Verification Step |
|:---|:---:|:---|:---|:---|:---|:---|
| **ISSUE-01** | **P2** | Backend & UI (`backend/app.py`, `backend/templates/index.html`) | **NLP User Feedback Module is completely missing.** Academic requirement states "NLP-based user feedback analysis, potentially using TextBlob", but no route or UI exists. | Feature was not implemented into the revised single-page Flask application. | 1. Add `textblob` to `requirements.txt`.<br>2. Add `/api/feedback` POST route in `backend/app.py` taking `{text, rating}` and computing sentiment polarity (-1.0 to +1.0) and subjectivity.<br>3. Store feedback in `scans.db` under a new `feedback` table.<br>4. Add feedback form modal in `backend/templates/index.html`. | Submit feedback via web UI; verify sentiment score computed and stored in SQLite. |
| **ISSUE-02** | **P2** | UI (`backend/templates/index.html:199-207`) | **Hospital discovery relies strictly on a static Google Maps iframe embed.** It does not use Places API, does not query live hospital details (phone, doctor name, distance), and fails when offline or behind firewalls. | Implementation used standard zero-key iframe embed `https://www.google.com/maps?q=eye+hospital...&output=embed` instead of Places API backend proxy. | 1. Keep the iframe embed as a robust zero-cost fallback.<br>2. (Optional) Provide a backend route `/api/hospitals?lat=...&lng=...` querying OpenStreetMap Overpass API (free) or Google Places API (if API key provided in `.env`) to return structured JSON cards with hospital names and addresses. | Verify hospital list renders structured hospital cards alongside the map. |
| **ISSUE-03** | **P1** | `crop_dataset.py:5-6` | **Hardcoded absolute paths in `crop_dataset.py`.** Script specifies `input_dir = "D:/cataract/dataset"`, causing `FileNotFoundError` if executed on machines where the folder is `cataractdetection/cataract` or different drives. | Developer hardcoded earlier machine path during initial dataset preparation. | Replace with portable relative paths: `os.path.join(BASE_DIR, "dataset")` and `os.path.join(BASE_DIR, "dataset_cropped")`. | Run `crop_dataset.py` from any directory without error. |
| **ISSUE-04** | **P3** | `frontend/index.html` | **Obsolete legacy HTML file in `frontend/`.** Contains an outdated 71-line prototype expecting `data.result` from backend. Does not interact with `backend/app.py`. | Leftover from initial proof-of-concept before `backend/templates/index.html` was created. | Archive or add a clear deprecation header indicating that active template is `backend/templates/index.html`. | Prevent confusing future developers. |
| **ISSUE-05** | **P3** | `README.md` | **README is a 10-line placeholder from an external GitHub repo.** Does not explain how to set up, install, run, or test the cataract detection system. | Repository was initialized from external clone (`sjchoi86/retina_dataset`) without project-specific README. | Replace with comprehensive project documentation including setup commands, API documentation, and architecture description. | Follow README from a fresh checkout to run the app. |
| **ISSUE-06** | **P3** | `backend/recovered_app.py`, `backend/recovered_app_lines.txt` | **Unused crash-recovery artifacts.** `recovered_app.py` is 0 bytes; `recovered_app_lines.txt` is 43 KB. | Leftover from a file-recovery event during development. | Clean up or move to `doc/archive/` to keep root clean. | Verify clean git status. |

---

## 2. Step-by-Step Implementation Sequence

```mermaid
flowchart TD
    Step1["Step 1: Path & Code Hygiene\n- Fix crop_dataset.py paths\n- Deprecate frontend/index.html\n- Clean scratch files"] --> Step2["Step 2: Implement NLP Feedback Module\n- Install TextBlob\n- Create feedback table in SQLite\n- Add POST /api/feedback route\n- Add Feedback UI modal"]
    Step2 --> Step3["Step 3: Enhance Hospital Module\n- Keep zero-key Google Map embed\n- Add structured hospital directory/contact cards\n- Graceful handling of geolocation denial"]
    Step3 --> Step4["Step 4: Academic Handover & Documentation\n- Update project README.md\n- Assemble final presentation slides aligning with actual code\n- Prepare Viva Voce demo script"]
```

---

## 3. Measurable Acceptance Criteria for Final Sign-Off

1. **Inference Reliability:**
   - Both Cataract and Normal images consistently yield accurate, calibrated predictions matching test set benchmarks (Accuracy $\ge 90\%$, Cataract Sensitivity $\ge 85\%$).
   - Blurry (< threshold 60) or low-resolution (< 100x100) images are rejected with clear user guidance.

2. **Explainability:**
   - Grad-CAM heatmap overlays must align with the detected eye crop and reflect high activation on the lens/pupil region.

3. **User Feedback:**
   - Users can type qualitative feedback in the UI and receive sentiment feedback. Submissions are stored in SQLite.

4. **Academic Compliance:**
   - All presentation claims in `doc/finalpptsem6.pptx` must match empirical results in `metrics.json` and code behavior in `backend/app.py`. No exaggerated or fabricated claims.
