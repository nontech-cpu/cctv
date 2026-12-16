@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   VisionOps Office PC One-Time Setup (Firewall + Auto-Start)
echo ============================================================

:: Check for Administrator privileges (needed for Windows Firewall + Task Scheduler)
net session >nul 2>&1
if not %errorlevel%==0 (
    echo [Action Required] Requesting Administrator permission for Firewall ^& Auto-Start...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

echo [1/4] Checking Python 3.11+, Node.js LTS, and Git (auto-installs if missing)...
call "%~dp0ensure_runtime.bat" --with-git
if errorlevel 1 (
    echo [Error] Runtime prerequisites failed. Please ensure internet access and re-run.
    pause
    exit /b 1
)

echo [2/4] Allowing TCP ports 8000 (Backend) and 5173 (Dashboard) in Windows Firewall...
netsh advfirewall firewall delete rule name="VisionOps Backend 8000" >nul 2>&1
netsh advfirewall firewall add rule name="VisionOps Backend 8000" dir=in action=allow protocol=TCP localport=8000 >nul
netsh advfirewall firewall delete rule name="VisionOps Frontend 5173" >nul 2>&1
netsh advfirewall firewall add rule name="VisionOps Frontend 5173" dir=in action=allow protocol=TCP localport=5173 >nul

echo [3/4] Registering Windows Startup Task (zero 72-hour kill limit)...
set "TARGET_BAT=%~dp0start_office_server.bat"
set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$bat = $env:TARGET_BAT; " ^
  "$wd = $env:ROOT_DIR; " ^
  "$arg = '/c call \"' + $bat + '\" --autostart'; " ^
  "$action = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument $arg -WorkingDirectory $wd; " ^
  "$trigger = New-ScheduledTaskTrigger -AtLogOn; " ^
  "$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1); " ^
  "Register-ScheduledTask -TaskName 'VisionOps_Office_Server' -Action $action -Trigger $trigger -Settings $settings -RunLevel Highest -Force | Out-Null"

if %errorlevel%==0 (
    echo [OK] Scheduled task 'VisionOps_Office_Server' registered for automatic startup!
) else (
    echo [Warn] Scheduled task setup failed; adding shortcut to Windows Startup folder instead...
    powershell -NoProfile -Command "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut([Environment]::GetFolderPath('Startup') + '\VisionOps_Office_Server.lnk'); $s.TargetPath = $env:TARGET_BAT; $s.Arguments = '--autostart'; $s.WorkingDirectory = $env:ROOT_DIR; $s.WindowStyle = 7; $s.Save()"
)

echo [4/4] Preventing Windows Sleep when plugged in (recommended for 24/7 server)...
powercfg /change standby-timeout-ac 0 >nul 2>&1
powercfg /change hibernate-timeout-ac 0 >nul 2>&1

echo.
echo ============================================================
echo   Setup Complete! Starting Office Server now...
echo ============================================================
call "%~dp0start_office_server.bat"
echo.
pause
endlocal
