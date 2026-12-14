#!/usr/bin/env bash
# Invoked by Hush when paste_method="external_script".
# Sends transcribed text directly to Friday with zero python startup overhead.

TEXT="${1:-}"
if [ -z "$TEXT" ] && [ ! -t 0 ]; then
    TEXT="$(cat)"
fi

/usr/bin/curl -sS --max-time 1 \
    -X POST "http://127.0.0.1:${FRIDAY_WEBHOOK_PORT:-${VOXPILOT_WEBHOOK_PORT:-9876}}/transcribe" \
    -H "Content-Type: text/plain; charset=utf-8" \
    --data-binary "$TEXT" \
    >/dev/null 2>&1 || true

