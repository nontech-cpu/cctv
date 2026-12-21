@echo off
setlocal
cd /d "%~dp0"
title VisionOps - Stop All Services

echo ============================================================
echo   VisionOps CCTV AI - Stopping Background Services
echo ============================================================

set "_ROOT=%~dp0"
if "%_ROOT:~-1%"=="\" set "_ROOT=%_ROOT:~0,-1%"

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$root = '%_ROOT%'.ToLowerInvariant(); " ^
  "$selfPid = $PID; " ^
  "$procs = Get-CimInstance Win32_Process | Where-Object { " ^
  "  ($_.ProcessId -ne $selfPid) -and ( " ^
  "    ($_.CommandLine -and $_.CommandLine.ToLowerInvariant().Contains($root)) " ^
  "    -or ($_.Name -eq 'cmd.exe' -and $_.CommandLine -match 'VisionOps') " ^
  "  ) " ^
  "}; " ^
  "$stopped = 0; " ^
  "foreach ($p in $procs) { " ^
  "  if ($p.CommandLine -and $p.CommandLine.ToLowerInvariant().Contains('stop_visionops.bat')) { continue } " ^
  "  if ($p.CommandLine -and $p.CommandLine.ToLowerInvariant().Contains('uninstall_visionops.bat')) { continue } " ^
  "  try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop; $stopped++ } catch {} " ^
  "}; " ^
  "Write-Host ('[OK] Stopped ' + $stopped + ' VisionOps process(es).')"

ping -n 2 127.0.0.1 >nul
endlocal
