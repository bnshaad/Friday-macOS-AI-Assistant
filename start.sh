#!/usr/bin/env bash
# Quick-launch Friday
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Ensure Ollama is running
if ! pgrep -x "ollama" >/dev/null 2>&1; then
    echo "Starting Ollama..."
    open -a Ollama
    sleep 3
fi

# Load .env if present, or fall back to GEMINI_API_KEY from ~/.zshrc if unset
if [ -f "$SCRIPT_DIR/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/.env"
    set +a
fi

if [ -z "${GEMINI_API_KEY:-}" ] && [ -f "$HOME/.zshrc" ]; then
    ZSH_KEY="$(grep -E '^[[:space:]]*export[[:space:]]+GEMINI_API_KEY=' "$HOME/.zshrc" | tail -1 | sed -E 's/^[^=]+=//; s/^["'\'']//; s/["'\'']$//')"
    if [ -n "$ZSH_KEY" ]; then
        export GEMINI_API_KEY="$ZSH_KEY"
    fi
fi

# Stop any stale/suspended instances or leftover port 9876 listeners
pkill -9 -f "friday.py|voxpilot.py" >/dev/null 2>&1 || true
lsof -ti :9876 | xargs kill -9 >/dev/null 2>&1 || true
sleep 0.3

# Activate venv
source "$SCRIPT_DIR/.venv/bin/activate"

# Launch Friday
exec python3 friday.py "$@"
