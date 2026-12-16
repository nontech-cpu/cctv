@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   VisionOps CCTV AI Monitoring System - Windows Dev Launcher
echo ============================================================

if not exist ".env" (
    echo [Setup] Creating .env from .env.example...
    copy /Y ".env.example" ".env" >nul
)

call "%~dp0ensure_runtime.bat"
if errorlevel 1 (
    pause
    exit /b 1
)
set "PYTHON_CMD=%VISION_PYTHON_CMD%"
set "NPM_CMD=%VISION_NPM_CMD%"

if not exist ".venv\Scripts\python.exe" (
    echo [Setup] Creating Python virtual environment with "%PYTHON_CMD%"...
    "%PYTHON_CMD%" -m venv .venv
    if errorlevel 1 (
        echo [Error] Failed to create Python virtual environment.
        pause
        exit /b 1
    )
    if not exist ".venv\Scripts\python.exe" (
        echo [Error] Virtual environment python.exe was not created.
        pause
        exit /b 1
    )
)

echo [Setup] Installing / verifying Backend and Vision-Engine dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r backend\requirements.txt -r vision-engine\requirements.txt
if errorlevel 1 (
    echo [Error] Python dependency installation failed.
    pause
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo [Setup] Installing Frontend npm dependencies...
    pushd frontend
    call "%NPM_CMD%" install
    if errorlevel 1 (
        popd
        echo [Error] Frontend npm install failed.
        pause
        exit /b 1
    )
    popd
)

echo [Launch] Starting FastAPI Backend on http://localhost:8000 ...
start "VisionOps Backend" cmd /k "cd /d "%~dp0backend" && "%~dp0.venv\Scripts\python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port 8000"

timeout /t 3 /nobreak >nul

echo [Launch] Starting React Frontend on http://localhost:5173 ...
start "VisionOps Frontend" cmd /k "cd /d "%~dp0frontend" && "%NPM_CMD%" run dev"

echo [Launch] Starting Hardware-Adaptive Vision Engine...
start "VisionOps Vision Engine" cmd /k "cd /d "%~dp0vision-engine" && "%~dp0.venv\Scripts\python.exe" -m app.main"

echo.
echo All services launched!
echo   Dashboard:       http://localhost:5173
echo   Zone Calibrator: http://localhost:5173/calibrate
echo   Waiter Mobile:   http://localhost:5173/waiter
echo   Backend API:     http://localhost:8000/docs
echo.
endlocal
