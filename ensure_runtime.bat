@echo off
:: Shared runtime verifier & silent auto-installer for Python 3.11+, Node.js LTS, and optional Git (--with-git).
:: Verifies actual stdout + real sys.executable path (immune to Windows Store stubs and pymanager 0-exit errors).

set "_NEED_GIT=0"
if /I "%~1"=="--with-git" set "_NEED_GIT=1"

set "_FOUND_PY="
set "_FOUND_NPM="
set "_FOUND_GIT="

call :CHECK_PYTHON
if not defined _FOUND_PY (
    echo [Setup] Python 3.10+ not found. Installing Python 3.11 automatically ^(Add to PATH^)...
    where py >nul 2>&1
    if not errorlevel 1 (
        echo [Setup] Trying py install 3.11...
        py install 3.11 <nul >nul 2>&1
        call :REFRESH_PATH
        call :CHECK_PYTHON
    )
)

if not defined _FOUND_PY (
    where winget >nul 2>&1
    if not errorlevel 1 (
        echo [Setup] Installing Python 3.11 via winget...
        winget install --id Python.Python.3.11 -e --silent --accept-package-agreements --accept-source-agreements --override "/quiet InstallAllUsers=1 PrependPath=1 Include_test=0"
        call :REFRESH_PATH
        call :CHECK_PYTHON
    )
)

if not defined _FOUND_PY (
    echo [Setup] Downloading official Python 3.11.9 installer ^(64-bit^)...
    powershell -NoProfile -ExecutionPolicy Bypass -Command ^
      "$ProgressPreference='SilentlyContinue'; " ^
      "$url='https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe'; " ^
      "$out=Join-Path $env:TEMP 'python-3.11.9-amd64.exe'; " ^
      "Invoke-WebRequest -Uri $url -OutFile $out -UseBasicParsing; " ^
      "$p = Start-Process -FilePath $out -ArgumentList '/quiet','InstallAllUsers=1','PrependPath=1','Include_test=0' -Wait -PassThru; " ^
      "Remove-Item $out -Force -ErrorAction SilentlyContinue; " ^
      "if ($p.ExitCode -ne 0) { exit $p.ExitCode }"
    if errorlevel 1 (
        echo [Error] Automatic Python 3.11 installation failed. Please check internet connection.
        exit /b 1
    )
    call :REFRESH_PATH
    call :CHECK_PYTHON
)

if not defined _FOUND_PY (
    echo [Error] Python 3.10+ could not be detected after installation. Restart PC once and re-run.
    exit /b 1
)

call :CHECK_NODE
if not defined _FOUND_NPM (
    echo [Setup] Node.js LTS not found. Installing Node.js automatically...
    where winget >nul 2>&1
    if not errorlevel 1 (
        winget install --id OpenJS.NodeJS.LTS -e --silent --accept-package-agreements --accept-source-agreements --scope machine
    )
    call :REFRESH_PATH
    call :CHECK_NODE
)

if not defined _FOUND_NPM (
    echo [Setup] Downloading official Node.js LTS installer ^(64-bit^)...
    powershell -NoProfile -ExecutionPolicy Bypass -Command ^
      "$ProgressPreference='SilentlyContinue'; " ^
      "$rel = (Invoke-RestMethod 'https://nodejs.org/dist/index.json') | Where-Object { $_.lts } | Select-Object -First 1; " ^
      "$ver = $rel.version; " ^
      "$url = 'https://nodejs.org/dist/' + $ver + '/node-' + $ver + '-x64.msi'; " ^
      "$out = Join-Path $env:TEMP 'node-lts-x64.msi'; " ^
      "Invoke-WebRequest -Uri $url -OutFile $out -UseBasicParsing; " ^
      "$p = Start-Process -FilePath 'msiexec.exe' -ArgumentList '/i', ('\"' + $out + '\"'), '/qn', '/norestart' -Wait -PassThru; " ^
      "Remove-Item $out -Force -ErrorAction SilentlyContinue; " ^
      "if ($p.ExitCode -ne 0 -and $p.ExitCode -ne 3010) { exit $p.ExitCode }"
    if errorlevel 1 (
        echo [Error] Automatic Node.js installation failed. Please check internet connection.
        exit /b 1
    )
    call :REFRESH_PATH
    call :CHECK_NODE
)

if not defined _FOUND_NPM (
    echo [Error] Node.js/npm could not be detected after installation. Restart PC once and re-run.
    exit /b 1
)

if "%_NEED_GIT%"=="1" (
    call :CHECK_GIT
    if not defined _FOUND_GIT (
        echo [Setup] Git not found. Installing Git for Windows automatically...
        where winget >nul 2>&1
        if not errorlevel 1 (
            winget install --id Git.Git -e --silent --accept-package-agreements --accept-source-agreements --scope machine
        )
        call :REFRESH_PATH
        call :CHECK_GIT
    )
    if not defined _FOUND_GIT (
        echo [Setup] Downloading official Git for Windows installer ^(64-bit^)...
        powershell -NoProfile -ExecutionPolicy Bypass -Command ^
          "$ProgressPreference='SilentlyContinue'; " ^
          "$rel = Invoke-RestMethod 'https://api.github.com/repos/git-for-windows/git/releases/latest'; " ^
          "$asset = $rel.assets | Where-Object { $_.name -match '^Git-.*-64-bit\.exe$' } | Select-Object -First 1; " ^
          "if (-not $asset) { throw 'Git 64-bit asset not found' }; " ^
          "$out = Join-Path $env:TEMP 'git-64-bit.exe'; " ^
          "Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $out -UseBasicParsing; " ^
          "$p = Start-Process -FilePath $out -ArgumentList '/VERYSILENT','/NORESTART','/NOCANCEL','/SP-' -Wait -PassThru; " ^
          "Remove-Item $out -Force -ErrorAction SilentlyContinue; " ^
          "if ($p.ExitCode -ne 0) { exit $p.ExitCode }"
        if errorlevel 1 (
            echo [Error] Automatic Git installation failed. Please check internet connection.
            exit /b 1
        )
        call :REFRESH_PATH
        call :CHECK_GIT
    )
    if not defined _FOUND_GIT (
        echo [Error] Git could not be detected after installation. Restart PC once and re-run.
        exit /b 1
    )
)

set "VISION_PYTHON_CMD=%_FOUND_PY%"
set "VISION_NPM_CMD=%_FOUND_NPM%"
if defined _FOUND_GIT set "VISION_GIT_CMD=%_FOUND_GIT%"
exit /b 0

:CHECK_PYTHON
set "_FOUND_PY="
call :PROBE_PY_EXE "py -3.11"
if defined _FOUND_PY exit /b 0
call :PROBE_PY_EXE "py -3.12"
if defined _FOUND_PY exit /b 0
call :PROBE_PY_EXE "python"
if defined _FOUND_PY exit /b 0
for %%P in (
    "%ProgramFiles%\Python311\python.exe"
    "%LocalAppData%\Programs\Python\Python311\python.exe"
    "%LocalAppData%\Python\pythoncore-3.11-64\python.exe"
    "%ProgramFiles%\Python312\python.exe"
    "%LocalAppData%\Programs\Python\Python312\python.exe"
    "%LocalAppData%\Python\pythoncore-3.12-64\python.exe"
) do (
    if not defined _FOUND_PY if exist "%%~P" call :PROBE_PY_EXE """%%~P"""
)
exit /b 0

:PROBE_PY_EXE
set "_CAND=%~1"
if "%_CAND%"=="" exit /b 0
set "_PROBE_OUT="
for /f "usebackq delims=" %%R in (`%_CAND% -c "import sys, venv; print('VISION_PY_OK|' + sys.executable) if sys.version_info >= (3, 10) else None" 2^>nul`) do set "_PROBE_OUT=%%R"
if not defined _PROBE_OUT exit /b 0
for /f "tokens=1,2 delims=|" %%A in ("%_PROBE_OUT%") do (
    if "%%A"=="VISION_PY_OK" if exist "%%~B" set "_FOUND_PY=%%~B"
)
exit /b 0

:CHECK_NODE
set "_FOUND_NPM="
where npm.cmd >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%N in ('where npm.cmd 2^>nul') do call :PROBE_NPM "%%~N"
    if defined _FOUND_NPM exit /b 0
)
if exist "%ProgramFiles%\nodejs\npm.cmd" call :PROBE_NPM "%ProgramFiles%\nodejs\npm.cmd"
if defined _FOUND_NPM exit /b 0
if exist "%LocalAppData%\Programs\nodejs\npm.cmd" call :PROBE_NPM "%LocalAppData%\Programs\nodejs\npm.cmd"
exit /b 0

:PROBE_NPM
if defined _FOUND_NPM exit /b 0
if not exist "%~1" exit /b 0
for /f "delims=" %%V in ('call "%~1" --version 2^>nul') do (
    if not "%%V"=="" set "_FOUND_NPM=%~1"
)
exit /b 0

:CHECK_GIT
set "_FOUND_GIT="
where git.exe >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%G in ('where git.exe 2^>nul') do call :PROBE_GIT "%%~G"
    if defined _FOUND_GIT exit /b 0
)
if exist "%ProgramFiles%\Git\cmd\git.exe" call :PROBE_GIT "%ProgramFiles%\Git\cmd\git.exe"
if defined _FOUND_GIT exit /b 0
if exist "%LocalAppData%\Programs\Git\cmd\git.exe" call :PROBE_GIT "%LocalAppData%\Programs\Git\cmd\git.exe"
exit /b 0

:PROBE_GIT
if defined _FOUND_GIT exit /b 0
if not exist "%~1" exit /b 0
for /f "delims=" %%V in ('"%~1" --version 2^>nul') do (
    if not "%%V"=="" set "_FOUND_GIT=%~1"
)
exit /b 0

:REFRESH_PATH
for /f "usebackq delims=" %%E in (`powershell -NoProfile -Command "[System.Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [System.Environment]::GetEnvironmentVariable('Path','User')"`) do set "PATH=%%E"
if exist "%ProgramFiles%\Python311" set "PATH=%ProgramFiles%\Python311;%ProgramFiles%\Python311\Scripts;%PATH%"
if exist "%LocalAppData%\Programs\Python\Python311" set "PATH=%LocalAppData%\Programs\Python\Python311;%LocalAppData%\Programs\Python\Python311\Scripts;%PATH%"
if exist "%ProgramFiles%\nodejs" set "PATH=%ProgramFiles%\nodejs;%PATH%"
if exist "%ProgramFiles%\Git\cmd" set "PATH=%ProgramFiles%\Git\cmd;%PATH%"
exit /b 0
