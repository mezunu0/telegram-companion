@echo off
setlocal
cd /d "%~dp0"

py -3 -m venv .venv
if errorlevel 1 python -m venv .venv
if errorlevel 1 (
  echo Could not create a virtualenv. Install Python 3.12 and try again.
  exit /b 1
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
  echo Could not activate the virtualenv.
  exit /b 1
)
".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)"
if errorlevel 1 (
  echo Python 3.12 or newer is required.
  exit /b 1
)
python -m pip install --upgrade pip
if errorlevel 1 exit /b 1
python -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

if not exist .env (
  copy /Y .env.example .env >nul
  if errorlevel 1 (
    echo Could not copy .env.example to .env
    exit /b 1
  )
)
if not exist prompts\personality.txt (
  copy /Y prompts\personality.example.txt prompts\personality.txt >nul
  if errorlevel 1 (
    echo Could not copy prompts\personality.example.txt
    exit /b 1
  )
)
if not exist prompts\system_prompt.txt (
  copy /Y prompts\system_prompt.example.txt prompts\system_prompt.txt >nul
  if errorlevel 1 (
    echo Could not copy prompts\system_prompt.example.txt
    exit /b 1
  )
)
if exist .env icacls .env /inheritance:r /grant:r "%USERNAME%:(R,W)" >nul 2>&1

echo.
echo Next steps:
echo 1. Open .env and fill the three required lines: TELEGRAM_TOKEN, XAI_API_KEY, and ALLOWED_USER_ID.
echo    Leave the optional section commented. Those three lines are enough to start.
echo 2. Edit prompts\personality.txt and prompts\system_prompt.txt.
echo 3. Start the bot with run.bat
exit /b 0
