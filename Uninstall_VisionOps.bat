@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title VisionOps CCTV AI - Clean Uninstaller

set "_QUIET=0"
set "_KEEP_DATA=0"
for %%A in (%*) do (
    if /I "%%~A"=="--quiet" set "_QUIET=1"
    if /I "%%~A"=="--keep-data" set "_KEEP_DATA=1"
)

echo ============================================================
echo   VisionOps CCTV AI - Clean Uninstaller
echo   Removes running processes, shortcuts, firewall rule,
echo   .venv, AI models, logs ^& optional cached model downloads.
echo ============================================================
echo   Install Folder: %~dp0
echo.

if "%_QUIET%"=="0" (
    set /p "_CONFIRM=Proceed with uninstalling VisionOps from this folder? [Y/N]: "
    if /I not "!_CONFIRM!"=="Y" (
        echo [Cancelled] Nothing was modified.
        pause
        exit /b 0
    )
)

echo [1/5] Stopping all running VisionOps processes...
call "%~dp0Stop_VisionOps.bat"
ping -n 2 127.0.0.1 >nul

echo [2/5] Removing Desktop ^& Windows Startup shortcuts...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$desktop = [Environment]::GetFolderPath('Desktop'); " ^
  "$startup = [Environment]::GetFolderPath('Startup'); " ^
  "foreach ($lnk in @((Join-Path $desktop 'VisionOps CCTV AI.lnk'), (Join-Path $startup 'VisionOps_CCTV_Server.lnk'), (Join-Path $startup 'VisionOps CCTV AI.lnk'))) { " ^
  "  if (Test-Path $lnk) { Remove-Item $lnk -Force -ErrorAction SilentlyContinue; Write-Host ('  Removed: ' + $lnk) } " ^
  "}"

echo [3/5] Removing Windows Firewall rule (port 8000)...
net session >nul 2>&1
if %errorlevel%==0 (
    netsh advfirewall firewall delete rule name="VisionOps Unified 8000" >nul 2>&1
    netsh advfirewall firewall delete rule name="VisionOps Office Server 8000" >nul 2>&1
    echo   [OK] Firewall rules cleared.
) else (
    echo   [Info] Run as Administrator if you want firewall port 8000 rule removed automatically.
)

echo [4/5] Removing Python .venv, AI models, build artifacts ^& logs...
for %%D in (".venv" "logs" "vision-engine\models" "frontend\node_modules" "frontend\.vite" "frontend\dist" "__pycache__" "backend\__pycache__" "vision-engine\__pycache__") do (
    if exist "%~dp0%%~D" (
        echo   Removing %%~D ...
        rmdir /s /q "%~dp0%%~D" >nul 2>&1
    )
)

if "%_KEEP_DATA%"=="0" (
    for %%F in (".env" "cctv_monitor.db" "cctv_monitor.db-wal" "cctv_monitor.db-shm" "backend\cctv_monitor.db" "backend\cctv_monitor.db-wal" "backend\cctv_monitor.db-shm") do (
        if exist "%~dp0%%~F" del /f /q "%~dp0%%~F" >nul 2>&1
    )
)

echo [5/5] Clearing cached VisionOps model downloads (InsightFace / HuggingFace VLM)...
set "_CLEAR_CACHE=0"
if "%_QUIET%"=="1" if "%_KEEP_DATA%"=="0" set "_CLEAR_CACHE=1"
if "%_QUIET%"=="0" (
    set /p "_CACHE_ANS=Also delete user-level HuggingFace ^& InsightFace caches (~2.8 GB)? [Y/N]: "
    if /I "!_CACHE_ANS!"=="Y" set "_CLEAR_CACHE=1"
)
if "!_CLEAR_CACHE!"=="1" (
    if exist "%USERPROFILE%\.cache\huggingface" rmdir /s /q "%USERPROFILE%\.cache\huggingface" >nul 2>&1
    if exist "%USERPROFILE%\.insightface" rmdir /s /q "%USERPROFILE%\.insightface" >nul 2>&1
    if exist "%APPDATA%\Ultralytics" rmdir /s /q "%APPDATA%\Ultralytics" >nul 2>&1
    echo   [OK] Shared AI download caches removed.
)

echo.
echo ============================================================
echo   UNINSTALL COMPLETE!
echo   You can now safely delete this folder: %~dp0
echo ============================================================
if "%_QUIET%"=="0" pause
endlocal
