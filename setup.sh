#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════
# Friday — Setup Script
# ═══════════════════════════════════════════════════════════════
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "╔══════════════════════════════════════════════════╗"
echo "║  Friday Mac Voice Assistant Setup               ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

# ── Check prerequisites ──────────────────────────────────────
check() {
    if command -v "$1" &>/dev/null; then
        echo "  ✅ $1 found: $(command -v "$1")"
        return 0
    else
        echo "  ❌ $1 not found"
        return 1
    fi
}

echo "Checking prerequisites..."
check python3
check ollama
check say

# Check Hush
if [ -d "/Applications/Hush.app" ]; then
    echo "  ✅ Hush.app installed"
else
    echo "  ⚠️  Hush.app not found in /Applications — install it for voice input"
fi

# Check OpenClaw
check openclaw || echo "     → Install from https://openclaw.ai"

# Check Ollama model
echo ""
echo "Checking Ollama models..."
if ollama list 2>/dev/null | grep -q "qwen3.5:4b"; then
    echo "  ✅ qwen3.5:4b model available"
else
    echo "  ⚠️  qwen3.5:4b not found — pulling now..."
    ollama pull qwen3.5:4b
fi

# ── Set up Python virtual environment ────────────────────────
echo ""
echo "Setting up Python virtual environment..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
echo "Installing Python dependencies..."
pip install -r requirements.txt --quiet

# ── Check Gemini API key ─────────────────────────────────────
echo ""
if [ -n "${GEMINI_API_KEY:-}" ]; then
    echo "  ✅ GEMINI_API_KEY is set"
else
    echo "  ⚠️  GEMINI_API_KEY not set"
    echo "     → Set it with: export GEMINI_API_KEY='your-key-here'"
    echo "     → Gemini engine will be unavailable without it"
fi

# ── Create log directory ─────────────────────────────────────
mkdir -p logs

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║  Setup complete!                                ║"
echo "║                                                  ║"
echo "║  Start Friday:                                  ║"
echo "║    python3 friday.py --menubar     (app + HUD)  ║"
echo "║    python3 friday.py               (voice mode) ║"
echo "║    python3 friday.py -i            (text mode)  ║"
echo "║    python3 friday.py --health      (check)      ║"
echo "╚══════════════════════════════════════════════════╝"
