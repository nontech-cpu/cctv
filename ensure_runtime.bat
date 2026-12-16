@echo off
:: Shared runtime verifier & silent auto-installer for Python 3.11+, Node.js LTS, and optional Git (--with-git).
:: Works with or without delayed expansion; exports VISION_PYTHON_CMD, VISION_NPM_CMD, and VISION_GIT_CMD.

set "_NEED_GIT=0"
if /I "%~1"=="--with-git" set "_NEED_GIT=1"

set "_FOUND_PY="
set "_FOUND_NPM="
set "_FOUND_GIT="

call :CHECK_PYTHON
if not defined _FOUND_PY (
    echo [Setup] Python 3.10+ not found. Installing Python 3.11 automatically ^(Add to PATH^)...
    where winget >nul 2>&1
    if not errorlevel 1 (
        winget install --id Python.Python.3.11 -e --silent --accept-package-agreements --accept-source-agreements --override "/quiet InstallAllUsers=1 PrependPath=1 Include_test=0"
    )
    call :REFRESH_PATH
    call :CHECK_PYTHON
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
py -3.11 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 (
    set "_FOUND_PY=py -3.11"
    exit /b 0
)
py -3.12 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 (
    set "_FOUND_PY=py -3.12"
    exit /b 0
)
python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 (
    set "_FOUND_PY=python"
    exit /b 0
)
for %%P in (
    "%ProgramFiles%\Python311\python.exe"
    "%LocalAppData%\Programs\Python\Python311\python.exe"
    "%ProgramFiles%\Python312\python.exe"
    "%LocalAppData%\Programs\Python\Python312\python.exe"
) do call :TRY_PY_PATH "%%~P"
exit /b 0

:TRY_PY_PATH
if defined _FOUND_PY exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 set "_FOUND_PY=%~1"
exit /b 0

:CHECK_NODE
set "_FOUND_NPM="
where npm.cmd >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%N in ('where npm.cmd 2^>nul') do call :SET_NPM_ONCE "%%~N"
    if defined _FOUND_NPM exit /b 0
)
if exist "%ProgramFiles%\nodejs\npm.cmd" (
    set "_FOUND_NPM=%ProgramFiles%\nodejs\npm.cmd"
    exit /b 0
)
if exist "%LocalAppData%\Programs\nodejs\npm.cmd" (
    set "_FOUND_NPM=%LocalAppData%\Programs\nodejs\npm.cmd"
    exit /b 0
)
exit /b 0

:SET_NPM_ONCE
if not defined _FOUND_NPM set "_FOUND_NPM=%~1"
exit /b 0

:CHECK_GIT
set "_FOUND_GIT="
where git.exe >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%G in ('where git.exe 2^>nul') do call :SET_GIT_ONCE "%%~G"
    if defined _FOUND_GIT exit /b 0
)
if exist "%ProgramFiles%\Git\cmd\git.exe" (
    set "_FOUND_GIT=%ProgramFiles%\Git\cmd\git.exe"
    exit /b 0
)
if exist "%LocalAppData%\Programs\Git\cmd\git.exe" (
    set "_FOUND_GIT=%LocalAppData%\Programs\Git\cmd\git.exe"
    exit /b 0
)
exit /b 0

:SET_GIT_ONCE
if not defined _FOUND_GIT set "_FOUND_GIT=%~1"
exit /b 0

:REFRESH_PATH
for /f "usebackq delims=" %%E in (`powershell -NoProfile -Command "[System.Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [System.Environment]::GetEnvironmentVariable('Path','User')"`) do set "PATH=%%E"
if exist "%ProgramFiles%\Python311" set "PATH=%ProgramFiles%\Python311;%ProgramFiles%\Python311\Scripts;%PATH%"
if exist "%ProgramFiles%\nodejs" set "PATH=%ProgramFiles%\nodejs;%PATH%"
if exist "%ProgramFiles%\Git\cmd" set "PATH=%ProgramFiles%\Git\cmd;%PATH%"
exit /b 0
