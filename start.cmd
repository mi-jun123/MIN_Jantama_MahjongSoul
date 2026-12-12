@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  echo First run: launch setup.cmd to prepare the local environment.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m quehun --open
if errorlevel 1 (
  echo Unable to start the table. Run setup.cmd or check port 8765.
  pause
  exit /b 1
)
