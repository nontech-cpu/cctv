@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

title VisionOps Local Try-On Studio Launcher

echo ============================================================
echo   VisionOps - Local Virtual Try-On Test Launcher (No CCTV)
echo ============================================================

if not exist ".env" (
    copy /Y ".env.example" ".env" >nul
)

call "%~dp0ensure_runtime.bat"
if errorlevel 1 (
    pause
    exit /b 1
)
set "NPM_CMD=%VISION_NPM_CMD%"

powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }" >nul 2>&1
if %errorlevel%==0 (
    echo [Info] Backend already running on http://localhost:8000
) else (
    echo [Launch] Starting FastAPI Backend on http://localhost:8000 ...
    start "VisionOps Local Backend" cmd /k "cd /d "%~dp0backend" && "%~dp0.venv\Scripts\python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port 8000"
    timeout /t 3 /nobreak >nul
)

powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 5173 -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }" >nul 2>&1
if %errorlevel%==0 (
    echo [Info] Frontend already running on http://localhost:5173
) else (
    echo [Launch] Starting React Frontend on http://localhost:5173 ...
    start "VisionOps Local Frontend" cmd /k "cd /d "%~dp0frontend" && "%NPM_CMD%" run dev -- --host 0.0.0.0 --port 5173"
    timeout /t 2 /nobreak >nul
)

echo.
echo Ready! Open in your browser:
echo   Try-On Studio: http://localhost:5173/try-on
echo   API Docs:      http://localhost:8000/docs
echo.
endlocal
