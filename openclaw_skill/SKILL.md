---
name: voxpilot
description: Control the user's Mac remotely via VoxPilot's local HTTP action server (apps, window tiling, screenshots, volume, calendar, mail, notes, web search).
---

# VoxPilot Mac Remote Control

When the user asks to perform a Mac action remotely (e.g., via Telegram, WhatsApp, or Discord), send the natural-language command to VoxPilot's local `/execute` endpoint:

```bash
curl -sS -X POST "http://127.0.0.1:9876/execute" \
  -H "Content-Type: application/json" \
  -d '{"command": "What is my battery level?"}'
```

## Supported Examples
- `"What is my battery level?"`
- `"Take a screenshot"`
- `"Lock screen"`
- `"Keep Mac awake for 60 minutes"`
- `"Open Safari and search for ..."`
- `"Snap window left"` / `"Split screen Safari and Terminal"`
- `"Check my calendar today"`
- `"Read my unread emails"`
- `"Clean up Desktop screenshots"`

Return the `output` field from the JSON response concisely to the user.

