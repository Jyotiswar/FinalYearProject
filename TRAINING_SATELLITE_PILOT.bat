@echo off
setlocal
cd /d "%~dp0"
set "PY=%GREENLEDGER_PYTHON%"
if not defined PY if exist "%~dp0module1\.venv\Scripts\python.exe" set "PY=%~dp0module1\.venv\Scripts\python.exe"
if not defined PY set "PY=python"
"%PY%" research\copernicus\fuse_satellite.py --scope agricultural --limit 5
exit /b %ERRORLEVEL%
