@echo off
setlocal
cd /d "%~dp0.."
set "HUMAN_PLAY_PYTHON=%~dp0..\.tools\lora-compat\venv\Scripts\python.exe"
if not exist "%HUMAN_PLAY_PYTHON%" (
  echo Local Python is missing. See human_play\README.md
  pause
  exit /b 1
)
"%HUMAN_PLAY_PYTHON%" -X utf8 -u -m human_play.segment --ocr --refine %*
pause
