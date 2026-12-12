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
echo Installing local table and manual analysis in .venv ...
"%PY%" -m pip install -e .
if errorlevel 1 goto failed
echo Installing local hand recognition for the live panel ...
"%PY%" -m pip install -r requirements-vision.txt
if errorlevel 1 (
  set "VISION_ERROR=1"
) else (
  "%PY%" scripts\setup_vision.py
  if errorlevel 1 set "VISION_ERROR=1"
)
echo Installing CPU inference for the practice table ...
"%PY%" -m pip install -r requirements-model.txt
if errorlevel 1 (
  set "MODEL_ERROR=1"
) else (
  "%PY%" scripts\setup_model.py
  if errorlevel 1 set "MODEL_ERROR=1"
)
if defined VISION_ERROR echo Hand recognition may be incomplete. Manual hand entry remains available.
if defined MODEL_ERROR echo Local Mortal models may be incomplete. Rules mode remains available.
if defined VISION_ERROR goto partial
if defined MODEL_ERROR goto partial
echo Ready. Open live.cmd for the live panel or start.cmd for local practice.
pause
exit /b 0
:partial
echo Check the messages above and run setup.cmd again to retry optional features.
pause
exit /b 2
:failed
echo Setup failed. Check Python and the network connection.
pause
exit /b 1
