@echo off
setlocal
cd /d "%~dp0.."
if not exist ".tools\lora-compat\venv\Scripts\python.exe" (
  echo Local recorder Python environment is missing.
  pause
  exit /b 1
)
".tools\lora-compat\venv\Scripts\python.exe" -X utf8 -u -m human_play.record %*
if errorlevel 1 pause
