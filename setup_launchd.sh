#!/usr/bin/env bash
# Opt-in LaunchAgent helper to run Friday automatically on Mac login.
# Usage: bash setup_launchd.sh enable | disable | status

set -euo pipefail

LABEL="com.friday.assistant"
PLIST_PATH="$HOME/Library/LaunchAgents/${LABEL}.plist"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$HOME/Library/Logs/Friday"
mkdir -p "$LOG_DIR" "$HOME/Library/LaunchAgents"

case "${1:-status}" in
  enable)
    cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>${SCRIPT_DIR}/start.sh</string>
    <string>--menubar</string>
  </array>
  <key>WorkingDirectory</key>
  <string>${SCRIPT_DIR}</string>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <false/>
  <key>StandardOutPath</key>
  <string>${LOG_DIR}/launchd.out.log</string>
  <key>StandardErrorPath</key>
  <string>${LOG_DIR}/launchd.err.log</string>
</dict>
</plist>
EOF
    plutil -lint "$PLIST_PATH"
    launchctl unload "$PLIST_PATH" >/dev/null 2>&1 || true
    launchctl load "$PLIST_PATH"
    echo "✅ Auto-start enabled ($PLIST_PATH)"
    ;;
  disable)
    launchctl unload "$PLIST_PATH" >/dev/null 2>&1 || true
    rm -f "$PLIST_PATH"
    echo "✅ Auto-start disabled."
    ;;
  status|*)
    if [ -f "$PLIST_PATH" ]; then
      echo "Auto-start plist installed: $PLIST_PATH"
      launchctl list | grep "$LABEL" || echo "Currently not loaded in launchctl."
    else
      echo "Auto-start is disabled. Run: bash setup_launchd.sh enable"
    fi
    ;;
esac

