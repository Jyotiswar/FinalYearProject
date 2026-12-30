@echo off
setlocal
echo Registering GreenLedger daily check at 08:00 local time.
echo Module 0 must be running. Close any existing module1 --scheduler terminal.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0INSTALL_DAILY_TASK.ps1"
exit /b %ERRORLEVEL%
