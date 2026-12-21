@echo off
setlocal
cd /d "%~dp0"
title VisionOps - Download Local Qwen2.5-VL-3B (100%% Free Offline VLM)

echo ============================================================
echo   VisionOps - One-Time Local VLM Setup (Qwen2.5-VL-3B INT4)
echo   100%% Free ^& Offline - Understands REAL Actions (No Hardcoding!)
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [Error] .venv not found! Run start_office_server.bat first.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m pip install -q openvino-genai huggingface-hub
".venv\Scripts\python.exe" "vision-engine\scripts\download_vlm_model.py" --threads 2
if errorlevel 1 (
    echo.
    echo [Error] VLM download/verification failed. Check internet connection and retry.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   SUCCESS! Local VLM is READY. Restarting Vision Engine will activate it.
echo ============================================================
pause
endlocal
