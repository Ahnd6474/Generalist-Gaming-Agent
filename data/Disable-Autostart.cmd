@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0collector\Launch.ps1" -DisableAutostart
pause
