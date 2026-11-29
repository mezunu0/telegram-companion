@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo No virtualenv yet. Run install.bat first.
  exit /b 1
)
".venv\Scripts\python.exe" -m companion.bot
