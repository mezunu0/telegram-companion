#!/usr/bin/env bash
# Create a virtualenv, install dependencies, and copy examples if needed.
# Does not use sudo and does not install a system service.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is not installed. Install Python 3.12 and run this again." >&2
  exit 1
fi

if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)'; then
  echo "Python 3.12 or newer is required. This interpreter is $(python3 -V)." >&2
  exit 1
fi

python3 -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example"
else
  echo "Kept the existing .env"
fi

if [ ! -f prompts/personality.txt ]; then
  cp prompts/personality.example.txt prompts/personality.txt
  echo "Created prompts/personality.txt"
else
  echo "Kept the existing prompts/personality.txt"
fi

if [ ! -f prompts/system_prompt.txt ]; then
  cp prompts/system_prompt.example.txt prompts/system_prompt.txt
  echo "Created prompts/system_prompt.txt"
else
  echo "Kept the existing prompts/system_prompt.txt"
fi

# Keep secrets readable only by this user. Do not print the files.
chmod 600 .env prompts/personality.txt prompts/system_prompt.txt 2>/dev/null || true

cat <<'EOF'

Next steps:
1. Open .env and fill the three required lines: TELEGRAM_TOKEN, XAI_API_KEY, and ALLOWED_USER_ID.
   Leave the optional section commented. Those three lines are enough to start.
2. Edit prompts/personality.txt and prompts/system_prompt.txt for your character.
3. Start the bot with ./run.sh
EOF
