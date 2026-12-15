#!/bin/zsh
set -euo pipefail

PROJECT_DIR="/Users/ashish/Projects/project-evidence-lab"
ENV_FILE="$PROJECT_DIR/.env"

echo "=========================================="
echo " Project Evidence Lab — Secure API Setup"
echo "=========================================="
echo "Target file: $ENV_FILE (gitignored, chmod 600)"
echo "Your input will NOT be echoed on screen."
echo ""

printf "Paste GEMINI_API_KEY and press Enter: "
IFS= read -rs API_KEY
echo ""

# Trim surrounding whitespace/newlines safely without printing the value
API_KEY="${API_KEY//$'\r'/}"
API_KEY="${API_KEY## }"
API_KEY="${API_KEY%% }"

if [[ ${#API_KEY} -lt 15 ]]; then
  echo "ERROR: Key looks empty or too short (length=${#API_KEY}). Nothing written."
  exit 1
fi

umask 077
printf "GEMINI_API_KEY=%s\n" "$API_KEY" > "$ENV_FILE"
chmod 600 "$ENV_FILE"
unset API_KEY

echo "SUCCESS: Saved GEMINI_API_KEY to .env (permissions: 600)."
echo "You may return to Antigravity and tell me you are done."
