@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  python -c "import sys; sys.exit(0 if (3,11) <= sys.version_info < (3,13) else 1)"
  if errorlevel 1 (
    echo Python 3.11 or 3.12 for Windows x64 is required.
    pause
    exit /b 1
  )
  python -m venv .venv
  if errorlevel 1 goto failed
)
echo Installing local table in .venv ...
"%PY%" -m pip install -e .
if errorlevel 1 goto failed
echo Installing CPU inference and verifying model files ...
"%PY%" -m pip install -r requirements-model.txt
if errorlevel 1 goto partial
"%PY%" scripts\setup_model.py
if errorlevel 1 goto partial
echo Ready. Open start.cmd to play.
pause
exit /b 0
:partial
echo Local table installed. Only the rules engine is guaranteed to work.
echo Check the warnings above and run setup.cmd again to retry the AI installation.
pause
exit /b 2
:failed
echo Setup failed. Check Python and the network connection.
pause
exit /b 1
