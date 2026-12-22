@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

if /I "%~1"=="--worker-backend" goto :WORKER_BACKEND
if /I "%~1"=="--worker-frontend" goto :WORKER_FRONTEND
if /I "%~1"=="--worker-vision" goto :WORKER_VISION

set "_MODE_DEV=0"
set "_NO_BROWSER=0"
set "_AUTOSTART=0"
set "_NO_UPDATE=0"
for %%A in (%*) do (
    if /I "%%~A"=="--dev" set "_MODE_DEV=1"
    if /I "%%~A"=="--no-browser" set "_NO_BROWSER=1"
    if /I "%%~A"=="--no-update" set "_NO_UPDATE=1"
    if /I "%%~A"=="--autostart" (
        set "_AUTOSTART=1"
        set "_NO_BROWSER=1"
    )
)

title VisionOps Always-On Office Server

:: Prevent AC idle sleep and Wi-Fi adapter power-saving sleep while plugged in
powercfg /change standby-timeout-ac 0 >nul 2>&1
powercfg /change hibernate-timeout-ac 0 >nul 2>&1
powercfg /setacvalueindex SCHEME_CURRENT 19cbb8fa-5279-450e-9fac-8a3d5fedd0c1 12bbebe6-58d6-4636-95bb-3217ef867c1a 0 >nul 2>&1
powercfg /setactive SCHEME_CURRENT >nul 2>&1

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
    echo [Info] To update from GitHub ^& restart, click 'Update VisionOps' ^(update_office_pc.bat^).
    if "%_NO_BROWSER%"=="0" (
        if exist "frontend\dist\index.html" if "%_MODE_DEV%"=="0" (
            start "" "http://localhost:8000"
        ) else (
            start "" "http://localhost:5173"
        )
    )
    goto :SHOW_URLS
)

:: Automatic 1-click GitHub sync on clean Office PCs (6s offline-safe timeout, skips if local edits exist)
if "%_NO_UPDATE%"=="0" if exist ".git" (
    set "_AUTO_GIT="
    where git.exe >nul 2>&1 && for /f "delims=" %%G in ('where git.exe 2^>nul') do if not defined _AUTO_GIT set "_AUTO_GIT=%%~G"
    if not defined _AUTO_GIT if exist "%ProgramFiles%\Git\cmd\git.exe" set "_AUTO_GIT=%ProgramFiles%\Git\cmd\git.exe"
    if not defined _AUTO_GIT if exist "%LocalAppData%\Programs\Git\cmd\git.exe" set "_AUTO_GIT=%LocalAppData%\Programs\Git\cmd\git.exe"
    if defined _AUTO_GIT (
        "!_AUTO_GIT!" diff --quiet >nul 2>&1
        if !errorlevel!==0 (
            "!_AUTO_GIT!" diff --cached --quiet >nul 2>&1
            if !errorlevel!==0 (
                echo [Update] Checking GitHub for latest VisionOps updates...
                powershell -NoProfile -ExecutionPolicy Bypass -Command ^
                  "$p = Start-Process -FilePath '!_AUTO_GIT!' -ArgumentList 'fetch','origin','main','--quiet' -NoNewWindow -PassThru; " ^
                  "if (-not $p.WaitForExit(6000)) { try { $p.Kill() } catch {}; exit 2 }; exit $p.ExitCode" >nul 2>&1
                if !errorlevel!==0 (
                    set "_CUR_SHA="
                    set "_REM_SHA="
                    for /f "delims=" %%H in ('"!_AUTO_GIT!" rev-parse HEAD 2^>nul') do set "_CUR_SHA=%%H"
                    for /f "delims=" %%R in ('"!_AUTO_GIT!" rev-parse origin/main 2^>nul') do set "_REM_SHA=%%R"
                    if defined _CUR_SHA if defined _REM_SHA if /I not "!_CUR_SHA!"=="!_REM_SHA!" (
                        echo [Update] New code found ^(!_REM_SHA:~0,7!^) - pulling automatically...
                        "!_AUTO_GIT!" pull --ff-only origin main >nul 2>&1
                        if !errorlevel!==0 (
                            if exist ".venv\Scripts\python.exe" (
                                for /f "delims=" %%F in ('"!_AUTO_GIT!" diff --name-only "!_CUR_SHA!" HEAD 2^>nul') do (
                                    echo %%F | findstr /I "requirements.txt" >nul && (
                                        echo [Update] Syncing updated Python dependencies...
                                        ".venv\Scripts\python.exe" -m pip install -r backend\requirements.txt -r vision-engine\requirements.txt --quiet
                                    )
                                )
                            )
                            echo [Update] Reloading updated launcher...
                            endlocal & "%~f0" --no-update %*
                        )
                    )
                )
            )
        )
    )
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
    ".venv\Scripts\python.exe" -c "import rfdetr, openvino_genai, huggingface_hub, clip, ftfy, regex" >nul 2>&1
    if errorlevel 1 (
        echo [Setup] Installing newly added RF-DETR, OpenVINO ^& CLIP dependencies...
        ".venv\Scripts\python.exe" -m pip install -r vision-engine\requirements.txt --quiet
    )
)

if not exist "frontend\dist\index.html" (
    if not exist "frontend\node_modules" (
        echo [Setup] Installing Frontend npm dependencies...
        pushd frontend
        call "%NPM_CMD%" install
        if errorlevel 1 (
            popd
            echo [Error] Frontend npm install failed.
            if "%_AUTOSTART%"=="0" pause
            exit /b 1
        )
        call "%NPM_CMD%" run build >nul 2>&1
        popd
    ) else (
        echo [Setup] Building Frontend dashboard bundle...
        pushd frontend
        call "%NPM_CMD%" run build >nul 2>&1
        popd
    )
) else if exist "frontend\node_modules" (
    powershell -NoProfile -Command "$distTs = (Get-Item 'frontend\dist\index.html').LastWriteTimeUtc; $newer = Get-ChildItem 'frontend\src' -Recurse -File | Where-Object { $_.LastWriteTimeUtc -gt $distTs } | Select-Object -First 1; if ($newer) { exit 0 } else { exit 1 }" >nul 2>&1
    if !errorlevel!==0 (
        echo [Setup] Frontend source changed — refreshing dashboard bundle...
        pushd frontend
        call "%NPM_CMD%" run build >nul 2>&1
        popd
    )
)

if not exist "logs" mkdir "logs"

:: Fast CLIP ViT-B/32 OpenVINO cache (~338 MB once, zero 2.5 GB Qwen lag); manual setup_local_vlm.bat still available
if not exist "vision-engine\models\clip_fast_vitb32_ov\clip_visual.xml" (
    echo [Setup] Building Fast CLIP ViT-B/32 activity cache ^(logs\vlm_download.log^)...
    start "VisionOps CLIP Activity Setup" /min cmd /c call "%~dp0.venv\Scripts\python.exe" "%~dp0vision-engine\scripts\bootstrap_all_models.py" ^>^> "%~dp0logs\vlm_download.log" 2^>^&1
)

echo [Launch] Starting auto-restarting Unified Server (port 8000) minimized...
start "VisionOps Office Backend" /min cmd /c call "%~f0" --worker-backend

ping -n 4 127.0.0.1 >nul

if "%_MODE_DEV%"=="1" (
    echo [Launch] Starting Vite Dev Server ^(port 5173^) minimized...
    start "VisionOps Office Frontend" /min cmd /c call "%~f0" --worker-frontend
) else if not exist "frontend\dist\index.html" (
    echo [Launch] Starting Frontend Dashboard ^(port 5173 fallback^) minimized...
    start "VisionOps Office Frontend" /min cmd /c call "%~f0" --worker-frontend
)

echo [Launch] Starting auto-restarting Vision Engine minimized...
start "VisionOps Office Vision Engine" /min cmd /c call "%~f0" --worker-vision

:: Wait cleanly until backend /health responds OK before opening browser
if "%_NO_BROWSER%"=="0" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command ^
      "for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { break } } catch {}; Start-Sleep -Seconds 1 }" >nul 2>&1
    if exist "frontend\dist\index.html" if "%_MODE_DEV%"=="0" (
        start "" "http://localhost:8000"
    ) else (
        start "" "http://localhost:5173"
    )
)

:SHOW_URLS
echo.
echo ============================================================
echo   Office Server is Running! Open these URLs from ANY laptop/phone:
echo ============================================================
powershell -NoProfile -Command "$uiPort = if ((Test-Path 'frontend\dist\index.html') -and ('%_MODE_DEV%' -ne '1')) { '8000' } else { '5173' }; $ips = Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' -and $_.PrefixOrigin -ne 'WellKnown' -and $_.InterfaceAlias -notlike 'vEthernet*' -and $_.InterfaceAlias -notlike 'VMware*' }; if (-not $ips) { Write-Host ('  Local App: http://localhost:' + $uiPort) } else { foreach ($row in $ips) { $ip = $row.IPAddress; Write-Host ('  [' + $row.InterfaceAlias + ']'); Write-Host ('    Dashboard:  http://' + $ip + ':' + $uiPort); Write-Host ('    Attendance: http://' + $ip + ':' + $uiPort + '/attendance'); Write-Host ('    API Docs:   http://' + $ip + ':8000/docs'); Write-Host '' } }"
echo   Logs folder: %~dp0logs
echo ============================================================
if "%_AUTOSTART%"=="0" ping -n 8 127.0.0.1 >nul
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
set /a "_VIS_CRASHES=0"
:LOOP_VISION
cd /d "%~dp0vision-engine"
"%~dp0.venv\Scripts\python.exe" -m app.main >> "%~dp0logs\vision.log" 2>&1
set /a "_VIS_CRASHES+=1"
if %_VIS_CRASHES% GEQ 5 (
    echo [%date% %time%] Vision Engine crashed 5 times - pausing 30s to protect PC stability... >> "%~dp0logs\vision.log"
    ping -n 31 127.0.0.1 >nul
    set /a "_VIS_CRASHES=0"
) else (
    echo [%date% %time%] Vision Engine exited, restarting in 5s... >> "%~dp0logs\vision.log"
    ping -n 6 127.0.0.1 >nul
)
goto :LOOP_VISION
