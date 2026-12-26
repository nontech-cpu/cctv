@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

title VisionOps Office PC One-Click Code Updater

set "_SILENT=0"
if /I "%~1"=="--silent" set "_SILENT=1"

echo ============================================================
echo   VisionOps Office PC - 1-Click GitHub Updater (Keeps DB!)
echo ============================================================

call "%~dp0ensure_runtime.bat" --with-git
if errorlevel 1 (
    echo [Error] Could not verify Git/Python/Node runtime.
    if "%_SILENT%"=="0" pause
    exit /b 1
)

set "GIT_EXE=%VISION_GIT_CMD%"
set "PY_EXE=%VISION_PYTHON_CMD%"
set "NPM_EXE=%VISION_NPM_CMD%"
set "REPO_URL=https://github.com/nontech-cpu/cctv.git"
set "_ROOT=%~dp0"
if "%_ROOT:~-1%"=="\" set "_ROOT=%_ROOT:~0,-1%"

if not exist "logs" mkdir "logs"
echo [%date% %time%] Starting 1-click update... >> "%~dp0logs\update.log"

echo [1/5] Stopping running VisionOps services cleanly before update...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$root = '%_ROOT%'.ToLowerInvariant(); " ^
  "$selfPid = $PID; " ^
  "$targets = Get-CimInstance Win32_Process | Where-Object { " ^
  "  ($_.ProcessId -ne $selfPid) -and ( " ^
  "    ($_.CommandLine -and $_.CommandLine.ToLowerInvariant().Contains($root)) " ^
  "    -or $_.CommandLine -match 'uvicorn app\.main:app' " ^
  "    -or $_.CommandLine -match 'start_office_server\.bat' " ^
  "    -or ($_.CommandLine -match 'vision-engine' -and $_.CommandLine -match 'app\.main') " ^
  "    -or ($_.CommandLine -match 'frontend' -and $_.CommandLine -match 'vite') " ^
  "  ) " ^
  "}; " ^
  "foreach ($p in $targets) { " ^
  "  if ($p.CommandLine -and ($p.CommandLine.ToLowerInvariant().Contains('update_office_pc.bat') -or $p.CommandLine.ToLowerInvariant().Contains('visionops_apply_update_'))) { continue } " ^
  "  Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue " ^
  "}"
ping -n 3 127.0.0.1 >nul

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

set "BEFORE_REV="
for /f "delims=" %%R in ('"%GIT_EXE%" rev-parse HEAD 2^>nul') do set "BEFORE_REV=%%R"

echo [3/5] Fetching latest updates from GitHub (preserving DB, photos ^& .env)...
"%GIT_EXE%" fetch origin main >> "%~dp0logs\update.log" 2>&1
if errorlevel 1 (
    echo [Error] Failed to download updates from GitHub. Check internet connection.
    echo [%date% %time%] ERROR: git fetch origin main failed >> "%~dp0logs\update.log"
    if "%_SILENT%"=="0" pause
    exit /b 1
)

set "REMOTE_REV="
for /f "delims=" %%R in ('"%GIT_EXE%" rev-parse origin/main 2^>nul') do set "REMOTE_REV=%%R"

if defined BEFORE_REV if /I "%BEFORE_REV%"=="%REMOTE_REV%" (
    if exist "frontend\dist\index.html" if exist ".venv\Scripts\python.exe" (
        echo [OK] Already running latest GitHub code ^(%REMOTE_REV:~0,7%^). Restarting server...
        if "%_SILENT%"=="0" if exist "vision-engine\scripts\configure_gemini_env.py" (
            ".venv\Scripts\python.exe" "vision-engine\scripts\configure_gemini_env.py" --prompt-if-missing
        )
        set "_START_FLAGS=--no-update"
        if "%_SILENT%"=="1" set "_START_FLAGS=--no-update --no-browser"
        endlocal & "%~dp0start_office_server.bat" %_START_FLAGS%
    )
)

:: Stage post-fetch reset + sync into TEMP so updating .bat files on disk never corrupts cmd.exe parsing
set "STAGE_CMD=%TEMP%\visionops_apply_update_%RANDOM%_%RANDOM%.cmd"
set "_START_FLAGS=--no-update"
if "%_SILENT%"=="1" set "_START_FLAGS=--no-update --no-browser"

(
echo @echo off
echo cd /d "%_ROOT%"
echo echo [3b/5] Applying latest files from origin/main...
echo "%GIT_EXE%" reset --hard origin/main ^>^> "%_ROOT%\logs\update.log" 2^>^&1
echo if errorlevel 1 ^(
echo     echo [Error] Failed to apply update cleanly.
echo     if "%_SILENT%"=="0" pause
echo     exit /b 1
echo ^)
echo set "_NEED_PIP=0"
echo set "_NEED_NPM_INSTALL=0"
echo set "_NEED_FE_BUILD=0"
echo if not exist ".venv\Scripts\python.exe" set "_NEED_PIP=1"
echo if not exist "frontend\dist\index.html" set "_NEED_FE_BUILD=1"
echo if not defined BEFORE_REV set "_NEED_PIP=1"
echo if not defined BEFORE_REV set "_NEED_NPM_INSTALL=1"
echo if not defined BEFORE_REV set "_NEED_FE_BUILD=1"
echo if defined BEFORE_REV (
echo     for /f "delims=" %%%%F in ^('"%GIT_EXE%" diff --name-only "%BEFORE_REV%" HEAD 2^^^>nul'^) do ^(
echo         echo %%%%F ^| findstr /I "requirements.txt" ^>nul ^&^& set "_NEED_PIP=1"
echo         echo %%%%F ^| findstr /I "frontend/package" ^>nul ^&^& set "_NEED_NPM_INSTALL=1"
echo         echo %%%%F ^| findstr /I "^frontend/" ^>nul ^&^& set "_NEED_FE_BUILD=1"
echo     ^)
echo ^)
echo echo [4/5] Syncing only changed dependencies...
echo if not exist ".venv\Scripts\python.exe" ^(
echo     "%PY_EXE%" -m venv .venv
echo     ".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
echo     set "_NEED_PIP=1"
echo ^)
echo if "!_NEED_PIP!"=="1" ^(
echo     echo   -^> Updating Python dependencies...
echo     ".venv\Scripts\python.exe" -m pip install -r backend\requirements.txt -r vision-engine\requirements.txt --quiet ^>^> "%_ROOT%\logs\update.log" 2^>^&1
echo ^) else ^(
echo     echo   -^> Python dependencies unchanged ^(skipped^).
echo ^)
echo if exist "frontend\package.json" if "!_NEED_FE_BUILD!"=="1" ^(
echo     pushd frontend
echo     if not exist "node_modules" set "_NEED_NPM_INSTALL=1"
echo     if "!_NEED_NPM_INSTALL!"=="1" ^(
echo         echo   -^> Installing Frontend npm packages...
echo         call "%NPM_EXE%" install --no-audit --no-fund ^>^> "%_ROOT%\logs\update.log" 2^>^&1
echo     ^)
echo     echo   -^> Building Frontend dashboard bundle...
echo     call "%NPM_EXE%" run build ^>^> "%_ROOT%\logs\update.log" 2^>^&1
echo     popd
echo ^)
echo if not exist "vision-engine\models\clip_fast_vitb32_ov\clip_visual.xml" ^(
echo     echo [4b/5] Preparing Fast CLIP ViT-B/32 OpenVINO cache...
echo     ".venv\Scripts\python.exe" "vision-engine\scripts\bootstrap_all_models.py" --write-env ^>^> "%_ROOT%\logs\update.log" 2^>^&1
echo ^)
echo if "%_SILENT%"=="0" if exist "vision-engine\scripts\configure_gemini_env.py" ^(
echo     ".venv\Scripts\python.exe" "vision-engine\scripts\configure_gemini_env.py" --prompt-if-missing
echo ^)
echo echo [5/5] Restarting VisionOps Office Server...
echo call "%_ROOT%\start_office_server.bat" %_START_FLAGS%
echo echo [%date% %time%] Update completed cleanly ^(%REMOTE_REV%^). ^>^> "%_ROOT%\logs\update.log"
echo start "" /b cmd /c "ping -n 3 127.0.0.1 >nul & del /f /q ""%%~f0"" >nul 2>&1"
) > "%STAGE_CMD%"

:: Transfer execution without CALL so cmd.exe never reads update_office_pc.bat again after reset
endlocal & "%STAGE_CMD%"
