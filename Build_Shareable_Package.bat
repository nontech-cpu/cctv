@echo off
setlocal
cd /d "%~dp0"
title VisionOps - Build Shareable Client Package

echo ============================================================
echo   VisionOps - Client Release Package Builder
echo   Outputs a clean shareable ZIP (strips private DB, videos ^& logs)
echo ============================================================

set "_BUNDLE_MODELS=0"
for %%A in (%*) do (
    if /I "%%~A"=="--bundle-models" set "_BUNDLE_MODELS=1"
)

set "DIST_DIR=%~dp0release"
set "STAGE_DIR=%DIST_DIR%\VisionOps_Client_Setup"
set "ZIP_PATH=%DIST_DIR%\VisionOps_Client_Portable.zip"

if exist "%STAGE_DIR%" rmdir /s /q "%STAGE_DIR%"
if exist "%ZIP_PATH%" del /f /q "%ZIP_PATH%"
mkdir "%STAGE_DIR%"

:: Ensure frontend\dist is freshly compiled so client gets instant port-8000 serving
if exist "frontend\node_modules" (
    echo [1/4] Building latest Frontend production bundle...
    pushd frontend
    call npm.cmd run build >nul 2>&1
    popd
)

echo [2/4] Copying clean Office CCTV source (excluding private DB/MP4/logs/.env ^& unused Try-On/Waiter files)...
robocopy "%~dp0backend" "%STAGE_DIR%\backend" /E /XD __pycache__ tests .pytest_cache tryon_media /XF tryon_routes.py tryon_schemas.py *.db *.db-wal *.db-shm *.pyc >nul
robocopy "%~dp0vision-engine\app" "%STAGE_DIR%\vision-engine\app" /E /XD __pycache__ /XF *.pyc >nul
robocopy "%~dp0vision-engine\scripts" "%STAGE_DIR%\vision-engine\scripts" /E /XD __pycache__ /XF *.pyc >nul
copy /Y "%~dp0vision-engine\requirements.txt" "%STAGE_DIR%\vision-engine\requirements.txt" >nul
if not exist "%STAGE_DIR%\vision-engine\models" mkdir "%STAGE_DIR%\vision-engine\models"

if "%_BUNDLE_MODELS%"=="1" (
    echo [2b] Bundling offline AI models ^(large USB package^)...
    robocopy "%~dp0vision-engine\models" "%STAGE_DIR%\vision-engine\models" /E >nul
)

robocopy "%~dp0frontend" "%STAGE_DIR%\frontend" /E /XD node_modules .vite /XF TryOn360Viewer.tsx VirtualTryOnPage.tsx WaiterMobileView.tsx >nul

for %%F in (
    .env.example
    Install_VisionOps.bat
    Stop_VisionOps.bat
    Uninstall_VisionOps.bat
    start_office_server.bat
    update_office_pc.bat
    ensure_runtime.bat
    setup_office_pc.bat
    setup_local_vlm.bat
    README.md
) do (
    if exist "%~dp0%%F" copy /Y "%~dp0%%F" "%STAGE_DIR%\%%F" >nul
)

echo [3/4] Writing client Quick-Start instructions...
(
echo VisionOps Office CCTV AI - Quick Start Guide
echo ===========================================
echo.
echo 1. Extract this entire ZIP folder to C:\VisionOps
echo 2. Double-click: Install_VisionOps.bat
echo    - Detects your PC specs ^(Total + Free RAM, CPU cores, NVIDIA GPU/VRAM^)
echo    - Installs Python, Node.js, optimal CUDA/OpenVINO runtime ^& AI Models
echo    - Auto-tunes Camera Resolution, FPS ^& VLM to match available resources
echo    - Creates a Desktop shortcut "VisionOps CCTV AI"
echo    - Opens the dashboard automatically at http://localhost:8000
echo.
echo Controls:
echo    start_office_server.bat            ^(Start Dashboard ^& AI Engine — auto-checks updates^)
echo    update_office_pc.bat               ^(1-Click GitHub Update ^& Restart, keeps DB^)
echo    Stop_VisionOps.bat                 ^(Stop all VisionOps background tasks^)
echo    Uninstall_VisionOps.bat            ^(Cleanly remove .venv, models, shortcuts ^& rules^)
echo    Install_VisionOps.bat --skip-vlm   ^(Skip 338 MB CLIP activity cache, Pose + RF-DETR only^)
) > "%STAGE_DIR%\HOW_TO_INSTALL.txt"

echo [4/4] Creating shareable ZIP: %ZIP_PATH% ...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Compress-Archive -Path '%STAGE_DIR%\*' -DestinationPath '%ZIP_PATH%' -Force"

if errorlevel 1 (
    echo [Error] Failed to create ZIP archive.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   READY TO SHARE!
echo   Folder: %STAGE_DIR%
echo   ZIP:    %ZIP_PATH%
echo ============================================================
endlocal
