@echo off
setlocal
cd /d "%~dp0"

title VisionOps Office PC One-Click Code Updater

echo ============================================================
echo   VisionOps Office PC - Git Code Updater (Keeps DB ^& Photos!)
echo ============================================================

call "%~dp0ensure_runtime.bat" --with-git
if errorlevel 1 (
    echo [Error] Could not verify Git/Python/Node runtime.
    if /I not "%~1"=="--silent" pause
    exit /b 1
)

set "GIT_EXE=%VISION_GIT_CMD%"
set "NPM_EXE=%VISION_NPM_CMD%"
set "REPO_URL=https://github.com/nontech-cpu/cctv.git"

echo [1/5] Stopping running Office Server processes cleanly before update...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$targets = Get-CimInstance Win32_Process | Where-Object { " ^
  "  ($_.CommandLine -match 'uvicorn app\.main:app' -or $_.CommandLine -match 'start_office_server\.bat' -or ($_.CommandLine -match 'vision-engine' -and $_.CommandLine -match 'app\.main') -or ($_.CommandLine -match 'frontend' -and $_.CommandLine -match 'vite')) " ^
  "  -and $_.ProcessId -ne $PID " ^
  "}; " ^
  "foreach ($p in $targets) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }"
ping -n 2 127.0.0.1 >nul

echo [2/5] Connecting to GitHub repository (%REPO_URL%)...
if not exist ".git" (
    "%GIT_EXE%" init
    "%GIT_EXE%" branch -M main
    "%GIT_EXE%" remote add origin "%REPO_URL%"
) else (
    "%GIT_EXE%" remote get-url origin >nul 2>&1
    if errorlevel 1 (
        "%GIT_EXE%" remote add origin "%REPO_URL%"
    ) else (
        "%GIT_EXE%" remote set-url origin "%REPO_URL%"
    )
)

echo [3/5] Pulling latest code updates (preserving cctv_monitor.db, .env, models)...
"%GIT_EXE%" fetch origin main
if errorlevel 1 (
    echo [Error] Failed to download updates from GitHub. Check internet / GitHub login.
    if /I not "%~1"=="--silent" pause
    exit /b 1
)
"%GIT_EXE%" reset --hard origin/main
if errorlevel 1 (
    echo [Error] Failed to apply downloaded update cleanly.
    if /I not "%~1"=="--silent" pause
    exit /b 1
)

echo [4/5] Syncing Python, Frontend ^& CLIP AI Models...
if not exist ".venv\Scripts\python.exe" (
    "%VISION_PYTHON_CMD%" -m venv .venv
    if errorlevel 1 (
        echo [Error] Failed to create Python virtual environment.
        if /I not "%~1"=="--silent" pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
)
".venv\Scripts\python.exe" -m pip install -r backend\requirements.txt -r vision-engine\requirements.txt --quiet
if errorlevel 1 (
    echo [Error] Python dependency sync failed. Check internet and retry.
    if /I not "%~1"=="--silent" pause
    exit /b 1
)
if exist "frontend\package.json" (
    pushd frontend
    call "%NPM_EXE%" install --no-audit --no-fund
    call "%NPM_EXE%" run build
    popd
)
if not exist "vision-engine\models\clip_fast_vitb32_ov\clip_visual.xml" (
    echo [4b/5] Preparing Fast CLIP ViT-B/32 OpenVINO cache ^(~338 MB once^)...
    ".venv\Scripts\python.exe" "vision-engine\scripts\bootstrap_all_models.py" --write-env
)

echo [5/5] Restarting VisionOps Office Server...
call "%~dp0start_office_server.bat"

echo.
echo ============================================================
echo   Update Complete! Latest code ^& CLIP AI are now live.
echo ============================================================
if /I not "%~1"=="--silent" ping -n 6 127.0.0.1 >nul
endlocal
