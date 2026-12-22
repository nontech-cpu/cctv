@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title VisionOps CCTV AI - 1-Click Installer

echo ============================================================
echo   VisionOps CCTV AI - Zero-Touch Software Installer
echo   Installs Python, Node.js, Dependencies, UI Build ^& AI Models
echo ============================================================
echo.

set "_SKIP_VLM=0"
set "_NO_LAUNCH=0"
for %%A in (%*) do (
    if /I "%%~A"=="--skip-vlm" set "_SKIP_VLM=1"
    if /I "%%~A"=="--no-launch" set "_NO_LAUNCH=1"
)

if not exist ".env" (
    if exist ".env.example" (
        echo [Setup] Creating default .env configuration...
        copy /Y ".env.example" ".env" >nul
    )
)

echo [1/6] Checking Python 3.11+ and Node.js LTS...
call "%~dp0ensure_runtime.bat"
if errorlevel 1 (
    echo [Error] Could not install Python/Node prerequisites. Check internet and retry.
    pause
    exit /b 1
)
set "PYTHON_CMD=%VISION_PYTHON_CMD%"
set "NPM_CMD=%VISION_NPM_CMD%"

echo [2/6] Setting up isolated Python environment (.venv) & Hardware Acceleration...
if not exist ".venv\Scripts\python.exe" (
    "%PYTHON_CMD%" -m venv .venv
    if errorlevel 1 (
        echo [Error] Failed to create Python virtual environment.
        pause
        exit /b 1
    )
)
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet

where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    echo [GPU] NVIDIA GPU detected - checking/installing CUDA-accelerated PyTorch...
    ".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --quiet >nul 2>&1
)

".venv\Scripts\python.exe" -m pip install -r backend\requirements.txt -r vision-engine\requirements.txt
if errorlevel 1 (
    echo [Error] Failed installing Python packages. Check internet connection and retry.
    pause
    exit /b 1
)

echo [3/6] Preparing Production Frontend Dashboard (single-port :8000)...
if not exist "frontend\dist\index.html" (
    pushd frontend
    if not exist "node_modules" call "%NPM_CMD%" install --no-audit --no-fund
    call "%NPM_CMD%" run build
    if errorlevel 1 (
        popd
        echo [Error] Frontend production build failed.
        pause
        exit /b 1
    )
    popd
) else (
    echo [OK] Pre-built frontend\dist already present.
)

echo [4/6] Profiling PC specs, downloading ^& verifying hardware-matched AI Models...
if "%_SKIP_VLM%"=="1" (
    ".venv\Scripts\python.exe" "vision-engine\scripts\bootstrap_all_models.py" --skip-vlm --write-env
) else (
    ".venv\Scripts\python.exe" "vision-engine\scripts\bootstrap_all_models.py" --write-env
)
if errorlevel 1 (
    echo [Warn] Some models had a download hiccup; they will retry automatically at runtime.
)

echo [5/6] Configuring Windows Firewall (port 8000), Anti-Sleep Power Policy ^& Desktop Shortcuts...
powercfg /change standby-timeout-ac 0 >nul 2>&1
powercfg /change hibernate-timeout-ac 0 >nul 2>&1
powercfg /setacvalueindex SCHEME_CURRENT 19cbb8fa-5279-450e-9fac-8a3d5fedd0c1 12bbebe6-58d6-4636-95bb-3217ef867c1a 0 >nul 2>&1
powercfg /setactive SCHEME_CURRENT >nul 2>&1
net session >nul 2>&1
if %errorlevel%==0 (
    netsh advfirewall firewall delete rule name="VisionOps Unified 8000" >nul 2>&1
    netsh advfirewall firewall add rule name="VisionOps Unified 8000" dir=in action=allow protocol=TCP localport=8000 >nul
)
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ws = New-Object -ComObject WScript.Shell; " ^
  "$desktop = [Environment]::GetFolderPath('Desktop'); " ^
  "$lnk = $ws.CreateShortcut((Join-Path $desktop 'VisionOps CCTV AI.lnk')); " ^
  "$lnk.TargetPath = '%~dp0start_office_server.bat'; " ^
  "$lnk.WorkingDirectory = '%~dp0'; " ^
  "$lnk.WindowStyle = 1; " ^
  "$lnk.Description = 'Launch VisionOps AI CCTV Monitoring & Attendance'; " ^
  "$lnk.Save(); " ^
  "if (Test-Path '%~dp0update_office_pc.bat') { " ^
  "  $ulnk = $ws.CreateShortcut((Join-Path $desktop 'Update VisionOps.lnk')); " ^
  "  $ulnk.TargetPath = '%~dp0update_office_pc.bat'; " ^
  "  $ulnk.WorkingDirectory = '%~dp0'; " ^
  "  $ulnk.WindowStyle = 1; " ^
  "  $ulnk.Description = 'One-Click Update VisionOps CCTV AI from GitHub & Restart'; " ^
  "  $ulnk.Save(); " ^
  "}" >nul 2>&1

echo.
echo ============================================================
echo   INSTALLATION COMPLETE!
echo   Desktop shortcut created: VisionOps CCTV AI
echo   App URL: http://localhost:8000
echo ============================================================

if "%_NO_LAUNCH%"=="1" (
    exit /b 0
)

echo [6/6] Starting VisionOps and opening browser...
call "%~dp0start_office_server.bat"
endlocal
