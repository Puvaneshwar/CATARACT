@echo off
echo ============================================================
echo CataractAI Clinical Screening System - Local Startup
echo ============================================================

REM Check if .venv exists
if exist .venv\Scripts\python.exe (
    echo Activating local virtual environment...
    .\.venv\Scripts\python.exe backend\app.py
) else (
    echo Python virtual environment not found in .venv. Using system python...
    python backend\app.py
)

pause
