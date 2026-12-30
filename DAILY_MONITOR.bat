@echo off
setlocal
cd /d "%~dp0module1"
set "PY=%GREENLEDGER_PYTHON%"
if not defined PY if exist "%~dp0module1\.venv\Scripts\python.exe" set "PY=%~dp0module1\.venv\Scripts\python.exe"
if not defined PY set "PY=python"
set "PYTHONUTF8=1"
set "MPLBACKEND=Agg"
if not exist "data\observations\monitoring" mkdir "data\observations\monitoring"
"%PY%" -u daily_monitor.py %* >> "data\observations\monitoring\launcher.log" 2>&1
set "RC=%ERRORLEVEL%"
echo Monitor exit code %RC%. See module1\data\observations\monitoring\launcher.log
exit /b %RC%
