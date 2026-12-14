# Friday — Mac AI Voice Assistant

> **On-device Parakeet STT → Fast Matcher / Qwen 3.5 / Gemini → Mac Actions & PDF/Screen Analysis → Kokoro Neural Voice + Live Subtitles**

Friday is a privacy-first macOS voice AI assistant packaged as a native desktop app (`Friday.app` / `Friday.dmg`) with a dark Hush-inspired control window, global shortcuts, floating live-subtitle pill, local Apple `PDFKit` document reader, and hands-free pause endpointing.

---

## Install from GitHub Releases

1. Download **`Friday.dmg`** from [Releases](https://github.com/bnshaad/Friday-Local-AI-Assistant/releases) (lightweight Apple Silicon installer; AI speech/voice models download on demand inside the app into `~/Library/Application Support/Friday/models`).
2. Open `Friday.dmg` and drag **Friday.app** into **Applications**.
3. Launch **Friday** and click **Download All** inside the **General** tab (or install [Ollama](https://ollama.com/download/mac) + `ollama pull qwen3.5:4b` for local LLM offline inference).
4. Grant **Microphone** (plus **Accessibility** for window tiling / Preview document lookup and **Screen Recording** for screen vision) in **About → macOS Permissions**.

---

## Global Shortcuts & Voice Commands

| Trigger | Action |
|---|---|
| `Option + Space` (customizable) | Toggle listening / Push-to-talk / Toggle window |
| `Option + R` | Reset listening (discard unwanted audio & restart fresh) |
| `Escape` | Stop speech and cancel active command & child processes |
| `Command + Shift + F` | Show / hide floating subtitle bar |
| `Control + Command + V` | Copy last spoken reply to clipboard |
| Say **`"Go to sleep"`** | Stop listening and quit Friday cleanly |

### What You Can Say
- **Open PDFs & Files (Offline PDFKit + Local AI):** `"Analyze the PDF I opened"`, `"What does chapter 5 say about ..."` (uses native `PDFKit` page retrieval + local Qwen; scanned/image PDFs fall back to local vision or ask before using Gemini)
- **Screen Context (Selected Text → Accessibility → Vision OCR → VLM):** `"What's on my screen?"` or `"Explain this"` (reads highlighted selection, Accessibility text, or active Preview PDF first, runs selective on-device Apple `Vision` OCR when needed, and asks explicit permission before sending screenshots/screen text to Gemini)
- **Mac Control & Split Screen:** `"Snap Preview left and Notes right"`, `"Set volume to 40"`, `"Dark mode on"` (`Accessibility` required for window tiling and UI clicks)
- **Apple Apps & Read-Only Gmail:** `"Good morning"`, `"Read my emails"`, `"What's on my calendar tomorrow?"`, `"Write a note about transformers"` (Gmail bridge is strictly read-only via your Apps Script `/exec` URL + `GMAIL_SCRIPT_SECRET` in `.env`, matched against `FRIDAY_SECRET` in Apps Script Properties, or configured in **General → Gmail Bridge**)
- **Web Search:** `"Search Google for ..."` (opens browser search; grounded online summaries require Gemini API access and `Local-Only Mode` off — otherwise reports that live online facts cannot be verified)
- **Clipboard & Memory:** `"Fix grammar in my clipboard"`, `"Remember my work email is ..."` (stored locally in SQLite; never automatically uploaded to Cloud AI)

---

## Privacy, Security & Known Limitations

- **Local-First AI vs. Gemini Cloud:** Parakeet STT, Kokoro TTS, SQLite memory, `PDFKit` text extraction, and Ollama (`qwen3.5:4b`) run on your Mac. Optional Gemini (`web_search` / grounded search / cloud escalation when local AI fails) requires `GEMINI_API_KEY` and internet access.
- **Local-Only Mode & Cloud Consent:** Enable **Local-Only Mode** in **General** to block all Gemini calls at both the router and `GeminiEngine` boundaries. When Cloud AI is enabled, sensitive content (screenshots, screen UI text, PDFs/documents, clipboard, notes, webpages) requires explicit `yes` confirmation before upload, and morning briefings (`Mail` + `Calendar`) stay strictly local. The active **Local AI / Cloud AI** badge reflects the current path.
- **Permissions Required:**
  - **Microphone:** Hands-free listening (`direct_mic`).
  - **Accessibility:** Active-app window titles, `PDFKit` document lookup via Preview/Skim, window tiling, and UI clicks/typing.
  - **Screen Recording:** Visual screenshots for `ask_screen`.
- **Restricted Shell & Action Risk Tiers:** Actions are classified as `safe`, `sensitive`, or `destructive`. Destructive or sensitive actions (`empty_trash`, `eject_drives`, `close_app`, closing/hiding windows, `lock_screen`, `sleep_display`, sensitive clicks) require explicit confirmation. Arbitrary `run_shell` (`shell=True`, command chaining `; && || | $()`, scripts `.sh`/`.py`/`.scpt`, `curl`, `python3`, `osascript`, `rm`, `sudo`, and access to credentials/`Downloads`/`Documents`) is blocked in favor of predefined Friday actions.
- **Known Limitations:** Image-only/scanned PDFs depend on multimodal vision quality if local-only; live web price/news answers cannot be verified offline; desktop packaging uses ad-hoc signing (`codesign --sign -`) rather than Apple notarization.

---

## Development & Building the DMG

**Requirements:** macOS 13+ on Apple Silicon (`arm64`), [Ollama](https://ollama.com/download/mac), and Homebrew Python 3.14 (`/opt/homebrew/opt/python@3.14`) if building `Friday.dmg`.

```bash
# Install Python dependencies into .venv and pull qwen3.5:4b via Ollama
bash setup.sh

# Launch menu bar app + floating pill (download ~837 MB speech/voice models in General → Download All)
bash start.sh --menubar

# Run the test suite
.venv/bin/python -m unittest discover -s tests

# Build slim GitHub-release Friday.dmg (downloads speech/voice models inside the app):
.venv/bin/python packaging/build_dmg.py

# Or bundle all 837 MB ONNX models offline inside Friday.dmg:
.venv/bin/python packaging/build_dmg.py --bundle-models
```

---

## License & Attribution

- Source code is licensed under the [MIT License](LICENSE).
- Speech recognition uses [`sherpa-onnx`](https://github.com/k2-fsa/sherpa-onnx) (`Apache-2.0`) with NVIDIA `parakeet-tdt-0.6b-v3` (`CC BY 4.0`) and Silero VAD, and local TTS uses `kokoro-onnx` with Kokoro v1.0.
