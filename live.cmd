@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  echo First run: launch setup.cmd to prepare the local environment.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m quehun --live
if errorlevel 1 (
  echo Unable to start the panel. Run setup.cmd or check port 8765.
  pause
  exit /b 1
)
