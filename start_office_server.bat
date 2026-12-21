@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

if /I "%~1"=="--worker-backend" goto :WORKER_BACKEND
if /I "%~1"=="--worker-frontend" goto :WORKER_FRONTEND
if /I "%~1"=="--worker-vision" goto :WORKER_VISION

title VisionOps Always-On Office Server

echo ============================================================
echo   VisionOps CCTV AI - Always-On Office Server Launcher
echo ============================================================

if not exist ".env" (
    echo [Setup] Creating .env from .env.example...
    copy /Y ".env.example" ".env" >nul
)

:: Guard against accidental double-launch on the same Office PC
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }" >nul 2>&1
if %errorlevel%==0 (
    echo [Info] VisionOps Backend is already running on port 8000!
    echo [Info] Close existing VisionOps windows first if you want to restart.
    goto :SHOW_URLS
)

call "%~dp0ensure_runtime.bat"
if errorlevel 1 (
    if /I not "%~1"=="--autostart" pause
    exit /b 1
)
set "PYTHON_CMD=%VISION_PYTHON_CMD%"
set "NPM_CMD=%VISION_NPM_CMD%"

if not exist ".venv\Scripts\python.exe" (
    echo [Setup] First-time setup: creating Python virtual environment with "%PYTHON_CMD%"...
    "%PYTHON_CMD%" -m venv .venv
    if errorlevel 1 (
        echo [Error] Failed to create Python virtual environment.
        if /I not "%~1"=="--autostart" pause
        exit /b 1
    )
    if not exist ".venv\Scripts\python.exe" (
        echo [Error] Virtual environment python.exe was not created.
        if /I not "%~1"=="--autostart" pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r backend\requirements.txt -r vision-engine\requirements.txt
    if errorlevel 1 (
        echo [Error] Python dependency installation failed.
        if /I not "%~1"=="--autostart" pause
        exit /b 1
    )
) else (
    ".venv\Scripts\python.exe" -c "import rfdetr, openvino_genai, huggingface_hub" >nul 2>&1
    if errorlevel 1 (
        echo [Setup] Installing newly added RF-DETR ^& OpenVINO VLM dependencies...
        ".venv\Scripts\python.exe" -m pip install -r vision-engine\requirements.txt --quiet
    )
)

if not exist "frontend\node_modules" (
    echo [Setup] Installing Frontend npm dependencies...
    pushd frontend
    call "%NPM_CMD%" install
    if errorlevel 1 (
        popd
        echo [Error] Frontend npm install failed.
        if /I not "%~1"=="--autostart" pause
        exit /b 1
    )
    popd
)

if not exist "logs" mkdir "logs"

:: Auto-kick off one-time local Qwen2.5-VL-3B OpenVINO download in background if not yet cached
if not exist "vision-engine\models\vlm\llmware_Qwen2.5-VL-3B-Instruct-ov-int4\*.xml" (
    echo [Setup] Starting one-time local Qwen2.5-VL-3B download in background (logs\vlm_download.log^)...
    start "VisionOps VLM One-Time Download" /min cmd /c call "%~dp0.venv\Scripts\python.exe" "%~dp0vision-engine\scripts\download_vlm_model.py" --threads 2 ^>^> "%~dp0logs\vlm_download.log" 2^>^&1
)

echo [Launch] Starting auto-restarting Backend (port 8000) minimized...
start "VisionOps Office Backend" /min cmd /c call "%~f0" --worker-backend

ping -n 5 127.0.0.1 >nul

echo [Launch] Starting auto-restarting Frontend Dashboard (port 5173) minimized...
start "VisionOps Office Frontend" /min cmd /c call "%~f0" --worker-frontend

echo [Launch] Starting auto-restarting Vision Engine minimized...
start "VisionOps Office Vision Engine" /min cmd /c call "%~f0" --worker-vision

:SHOW_URLS
echo.
echo ============================================================
echo   Office Server is Running! Open these URLs from ANY laptop/phone:
echo ============================================================
powershell -NoProfile -Command "$ips = Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' -and $_.PrefixOrigin -ne 'WellKnown' -and $_.InterfaceAlias -notlike 'vEthernet*' -and $_.InterfaceAlias -notlike 'VMware*' }; if (-not $ips) { Write-Host '  Local: http://localhost:5173' } else { foreach ($row in $ips) { $ip = $row.IPAddress; Write-Host ('  [' + $row.InterfaceAlias + ']'); Write-Host ('    Dashboard:  http://' + $ip + ':5173'); Write-Host ('    Attendance: http://' + $ip + ':5173/attendance'); Write-Host ('    API Docs:   http://' + $ip + ':8000/docs'); Write-Host '' } }"
echo   Logs folder: %~dp0logs
echo ============================================================
if /I not "%~1"=="--autostart" ping -n 11 127.0.0.1 >nul
exit /b 0

:WORKER_BACKEND
if not exist "logs" mkdir "logs"
:LOOP_BACKEND
cd /d "%~dp0backend"
"%~dp0.venv\Scripts\python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 >> "%~dp0logs\backend.log" 2>&1
echo [%date% %time%] Backend exited, restarting in 5s... >> "%~dp0logs\backend.log"
ping -n 6 127.0.0.1 >nul
goto :LOOP_BACKEND

:WORKER_FRONTEND
if not exist "logs" mkdir "logs"
:LOOP_FRONTEND
cd /d "%~dp0frontend"
if not defined NPM_CMD set "NPM_CMD=npm"
call "%NPM_CMD%" run dev -- --host 0.0.0.0 --port 5173 >> "%~dp0logs\frontend.log" 2>&1
echo [%date% %time%] Frontend exited, restarting in 5s... >> "%~dp0logs\frontend.log"
ping -n 6 127.0.0.1 >nul
goto :LOOP_FRONTEND

:WORKER_VISION
if not exist "logs" mkdir "logs"
:LOOP_VISION
cd /d "%~dp0vision-engine"
"%~dp0.venv\Scripts\python.exe" -m app.main >> "%~dp0logs\vision.log" 2>&1
echo [%date% %time%] Vision Engine exited, restarting in 5s... >> "%~dp0logs\vision.log"
ping -n 6 127.0.0.1 >nul
goto :LOOP_VISION
