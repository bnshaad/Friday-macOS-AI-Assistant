#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║  Friday v2 — Mac Voice AI Assistant                             ║
║                                                                  ║
║  Pipeline:                                                       ║
║   1. Hush (non-pasting external_script) or Direct Mic (VAD)     ║
║   2. Macros + Fast Matcher + PDFKit / Screen Context            ║
║   3. AI Router (Qwen 3.5 + Gemini Flash + OpenClaw) + Memory    ║
║   4. Mac Actions (AXUIElement, Apple Apps, Browser, System)     ║
║   5. Neural TTS (Kokoro ONNX / macOS say) + Native Desktop App  ║
╚══════════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import yaml

import actions.accessibility_actions  # noqa: F401 — registers AXUIElement actions
import actions.apple_apps  # noqa: F401 — registers Notes, Reminders, Calendar, Mail
import actions.gmail_bridge  # noqa: F401 — registers Gmail Apps Script actions
import actions.mac_utilities  # noqa: F401 — registers hardware & utility controls
import actions.window_tiling  # noqa: F401 — registers window tiling & split layouts
from actions.accessibility_actions import get_active_app_context
from actions.gmail_bridge import (
    generate_gmail_passphrase,
    get_apps_script_source,
    get_gmail_script_secret,
    get_gmail_script_url,
    is_gmail_configured,
    test_gmail_connection,
)
from actions.mac_actions import (
    VerificationResult,
    cancel_active_subprocesses,
    execute_action,
    get_action_retry_limit,
    get_action_risk,
    inspect_shell_command,
    is_action_error_result,
    list_actions,
    verify_action_outcome,
)
from dashboard import DashboardServer, PipelineTracker
from engines.base import is_error_response, resolve_action_name
from engines.fast_matcher import clean_utterance, match_compound
from engines.gemini_engine import GeminiEngine
from engines.privacy import CloudConsentRequired
from engines.router import IntentRouter, is_streamable_qa, needs_conversation_history
from memory_store import MemoryStore
from model_manager import ModelManager
from stt_bridge import (
    ClipboardSTTBridge,
    DirectMicBridge,
    HushHookBridge,
    HushManager,
    Transcription,
)
from tts_output import MacTTS

BASE_DIR = Path(os.environ.get("FRIDAY_RESOURCES_DIR") or Path(__file__).resolve().parent)
IS_APP_BUNDLE = os.environ.get("FRIDAY_APP_BUNDLE") == "1" or ".app/Contents/Resources" in str(BASE_DIR)
DATA_DIR = (Path.home() / "Library" / "Application Support" / "Friday") if IS_APP_BUNDLE else BASE_DIR
LOG_FORMAT = "%(asctime)s │ %(name)-20s │ %(levelname)-7s │ %(message)s"


def _ensure_gui_environment() -> None:
    """Ensure PATH and API keys load cleanly when launched as Friday.app from Finder."""
    extra_bins = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    cur_parts = os.environ.get("PATH", "").split(":") if os.environ.get("PATH") else []
    merged = list(dict.fromkeys(extra_bins + cur_parts))
    os.environ["PATH"] = ":".join(p for p in merged if p)

    wanted = ("GEMINI_API_KEY", "GMAIL_SCRIPT_URL", "GMAIL_SCRIPT_SECRET")
    missing = {k for k in wanted if not os.environ.get(k)}
    if not missing:
        return
    for env_file in (DATA_DIR / ".env", BASE_DIR / ".env", Path.home() / ".zshrc"):
        if not env_file.is_file() or not missing:
            continue
        for line in env_file.read_text(errors="replace").splitlines():
            for key in list(missing):
                m = re.match(rf'^\s*(?:export\s+)?{key}\s*=\s*["\']?([^"\'\s#]+)', line)
                if m:
                    os.environ[key] = m.group(1)
                    missing.discard(key)


def _save_env_secret(key: str, val: str) -> Path:
    """Persist sensitive URLs/passphrases only in gitignored DATA_DIR/.env (0600), never YAML."""
    env_path = DATA_DIR / ".env"
    env_path.parent.mkdir(parents=True, exist_ok=True)
    lines = env_path.read_text(encoding="utf-8", errors="replace").splitlines() if env_path.is_file() else []
    pat = re.compile(rf"^\s*(?:export\s+)?{re.escape(key)}\s*=")
    kept = [ln for ln in lines if not pat.match(ln)]
    if val:
        kept.append(f'{key}="{val}"')
        os.environ[key] = val
    else:
        os.environ.pop(key, None)
    env_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    env_path.chmod(0o600)
    return env_path


def _resolve_under(raw: str | Path, root: Path) -> Path:
    p = Path(os.path.expanduser(str(raw)))
    return p if p.is_absolute() else (root / p)


def setup_logging(config: dict) -> None:
    log_cfg = config.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO"))
    log_file = _resolve_under(log_cfg.get("file", "./logs/friday.log"), DATA_DIR)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file),
        ],
    )


logger = logging.getLogger("friday")


class CommandHistory:
    def __init__(self, path: str | Path):
        self.path = _resolve_under(path, DATA_DIR)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, entry: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(entry) + "\n")


class Friday:
    """Main Friday Mac voice assistant & automation controller."""

    def __init__(
        self,
        config_path: str = "./config/settings.yaml",
        manage_hush: bool | None = None,
    ) -> None:
        _ensure_gui_environment()
        default_cfg = _resolve_under(config_path, BASE_DIR)
        if IS_APP_BUNDLE and config_path == "./config/settings.yaml":
            user_cfg = DATA_DIR / "config" / "settings.yaml"
            user_cfg.parent.mkdir(parents=True, exist_ok=True)
            if not user_cfg.exists() and default_cfg.exists():
                shutil.copy2(default_cfg, user_cfg)
            self.config_file = user_cfg
        else:
            self.config_file = default_cfg

        with open(self.config_file) as f:
            self.config = yaml.safe_load(f) or {}

        setup_logging(self.config)
        logger.info("═" * 60)
        logger.info("  Friday v2 starting up...")
        logger.info("═" * 60)

        stt_cfg = self.config.get("stt", {})
        self.stt_engine_name = stt_cfg.get("engine", "hush_hook")
        self.webhook_port = int(stt_cfg.get("webhook_port", 9876))
        self.manage_hush = (
            bool(stt_cfg.get("manage_hush", True))
            if manage_hush is None
            else manage_hush
        )

        self.hush_manager = HushManager(
            hook_script_path=BASE_DIR / "hush_hook.sh",
            backup_path=DATA_DIR / "config" / ".hush_backup.json",
        )

        history_path = self.config.get("logging", {}).get(
            "history_file", "./logs/command_history.jsonl"
        )
        self.history = CommandHistory(history_path)
        local_model = self.config.get("ai", {}).get("engines", {}).get("qwen_local", {}).get("model", "")
        self.model_manager = ModelManager(BASE_DIR, DATA_DIR)
        self.tracker = PipelineTracker(
            history_path=self.history.path,
            stt_mode=self.stt_engine_name,
            model_name=local_model,
        )
        self.tracker.set_model_status(self.model_manager.status())

        if self.stt_engine_name == "direct_mic":
            dm_cfg = dict(stt_cfg.get("direct_mic", {}) or {})
            for key in ("silero_vad_model", "tokens", "encoder", "decoder", "joiner"):
                if dm_cfg.get(key):
                    dm_cfg[key] = str(self.model_manager.resolve_path(dm_cfg[key]))
            self.stt = DirectMicBridge(
                dm_cfg,
                on_vad_change=self._on_vad_change,
            )
        elif self.stt_engine_name == "clipboard":
            h_cfg = stt_cfg.get("hush", {})
            self.stt = ClipboardSTTBridge(
                poll_interval_ms=h_cfg.get("poll_interval_ms", 100),
                min_length=h_cfg.get("min_length", 2),
            )
        else:
            h_cfg = stt_cfg.get("hush", {})
            self.stt = HushHookBridge(
                webhook_port=self.webhook_port,
                poll_interval_ms=h_cfg.get("poll_interval_ms", 150),
                min_length=h_cfg.get("min_length", 2),
                execute_handler=self._remote_execute,
                external_server=True,
            )

        tts_cfg = self.config.get("tts", {})
        tts_engine = tts_cfg.get("engine", "macos_say")
        kokoro_cfg = dict(tts_cfg.get("kokoro", {}) or {})
        for key in ("model_path", "voices_path"):
            if kokoro_cfg.get(key):
                kokoro_cfg[key] = str(self.model_manager.resolve_path(kokoro_cfg[key]))
        self.tts = MacTTS(
            voice=tts_cfg.get("voice", "Samantha"),
            rate=int(tts_cfg.get("rate", 195)),
            engine=tts_engine,
            kokoro_config=kokoro_cfg,
            earcons=bool(tts_cfg.get("earcons", True)),
            on_subtitle=self.tracker.set_subtitle,
        )
        self.tts_enabled = tts_engine != "disabled"
        self.silent_on_action = bool(tts_cfg.get("silent_on_action", False))
        self.quiet_confirmations = bool(tts_cfg.get("quiet_confirmations", False))
        self.tracker.set_controls(paused=False, tts_enabled=self.tts_enabled)

        safety_cfg = self.config.get("safety", {}) or {}
        self.allow_shell = bool(safety_cfg.get("allow_shell", False))
        self.confirm_actions = (
            set(safety_cfg.get("confirm_actions", []))
            | set(self._DEFAULT_CONFIRM_ACTIONS)
        )
        self._audit_log_path = DATA_DIR / "logs" / "action_audit.jsonl"
        self._pending_confirmation: dict | None = None

        privacy_cfg = self.config.get("privacy", {}) or {}
        self.router = IntentRouter(self.config.get("ai", {}), privacy_config=privacy_cfg)
        self.tracker.set_controls(local_only=self.router.privacy.local_only)

        # Persistent SQLite memory (migrates legacy voxpilot_memory.db automatically)
        mem_cfg = self.config.get("memory", {})
        mem_path = _resolve_under(mem_cfg.get("db_path", "./logs/friday_memory.db"), DATA_DIR)
        legacy_mem = _resolve_under("./logs/voxpilot_memory.db", BASE_DIR)
        if not mem_path.exists() and legacy_mem.exists():
            mem_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(legacy_mem, mem_path)
        self.memory = MemoryStore(mem_path)
        self.max_conversation_turns = int(mem_cfg.get("max_turns", 12))
        self.conversation: list[dict[str, str]] = [
            t
            for t in self.memory.get_recent_turns(limit=self.max_conversation_turns)
            if not is_error_response(t.get("content", ""))
        ]

        # Custom voice macros
        raw_macros = self.config.get("macros", {}) or {}
        self.macros: dict[str, list[dict]] = {
            k.strip().lower(): v for k, v in raw_macros.items()
        }

        default_shortcuts = {
            "invoke": "Option + Space",
            "behavior": "toggle",
            "cancel": "Escape",
            "reset_listening": "Option + R",
            "toggle_hud": "Command + Shift + F",
            "paste_last": "Control + Command + V",
        }
        self.shortcuts: dict[str, str] = {
            **default_shortcuts,
            **(self.config.get("shortcuts", {}) or {}),
        }
        self.on_state_change: Callable[[str, str], None] | None = None
        self.on_quit_requested: Callable[[], None] | None = None
        self.on_shortcuts_changed: Callable[[dict[str, str]], None] | None = None
        self.on_system_action: Callable[[str], Any] | None = None

        self.dashboard = DashboardServer(
            tracker=self.tracker,
            port=self.webhook_port,
            execute_handler=self._remote_execute,
            control_handler=self._dashboard_control,
            transcribe_handler=getattr(self.stt, "_handle_webhook", None),
            config_handler=self.get_public_config,
            settings_handler=self.update_settings,
            system_handler=self.perform_system_action,
        )

        self._running = False
        self._quit_requested = False
        self._last_visual_action = ""
        self._hush_managed_active = False
        self.paused = False
        self._last_reset_wall_ts: float = 0.0
        self._models_ready_event = asyncio.Event()
        self._download_task: asyncio.Task | None = None
        self._active_cmd_task: asyncio.Task | None = None
        self._cancel_requested: bool = False
        self._cancel_dispatched_notes: list[str] = []

    def _refresh_model_paths(self) -> None:
        if isinstance(self.stt, DirectMicBridge):
            raw_dm = self.config.get("stt", {}).get("direct_mic", {}) or {}
            dm_cfg = dict(self.stt.config)
            for key in ("silero_vad_model", "tokens", "encoder", "decoder", "joiner"):
                raw_val = raw_dm.get(key) or dm_cfg.get(key)
                if raw_val:
                    dm_cfg[key] = str(self.model_manager.resolve_path(raw_val))
            self.stt.config = dm_cfg

        raw_kokoro = self.config.get("tts", {}).get("kokoro", {}) or {}
        k_cfg = dict(self.tts.kokoro_config)
        for key in ("model_path", "voices_path"):
            raw_val = raw_kokoro.get(key) or k_cfg.get(key)
            if raw_val:
                k_cfg[key] = str(self.model_manager.resolve_path(raw_val))
        self.tts.kokoro_config = k_cfg

    def _on_vad_change(self, speaking: bool) -> None:
        if self.paused or self.tts.is_playing:
            return
        self.tracker.on_vad_state(speaking)
        self._set_state("hearing" if speaking else "thinking")

    async def cancel_active_task(self) -> None:
        self._cancel_requested = True
        self.tts.stop()
        cancel_active_subprocesses()
        active_task = self._active_cmd_task
        cur = asyncio.current_task()
        if active_task and not active_task.done() and active_task is not cur:
            active_task.cancel()
            try:
                await active_task
            except (asyncio.CancelledError, Exception):
                pass
            finally:
                self._cancel_requested = False
        else:
            self._cancel_requested = False
            cur_state = self.tracker.snapshot().get("overall_state")
            if cur_state in ("thinking", "speaking"):
                self.tracker.finish_run("Cancelled.", 0.0, error=True)
                self._set_state("paused" if self.paused else "idle", "Cancelled")

    async def reset_listening(self) -> dict[str, Any]:
        """Discard unwanted heard audio, reset VAD buffer, cancel active task, and stay listening."""
        self._last_reset_wall_ts = time.time()
        if hasattr(self.stt, "reset_listening"):
            self.stt.reset_listening()
        await self.cancel_active_task()
        self.paused = False
        if hasattr(self.stt, "set_muted") and getattr(self.stt, "_muted", False):
            self.stt.set_muted(False)
        self.tracker.reset_listening_state("Listening reset — ready")
        self._set_state("idle", "Listening reset")
        await self._earcon_if_enabled("listen")
        return {"reset": True, "paused": self.paused}

    async def _dashboard_control(self, action: str) -> dict:
        if action == "reset_listening":
            return await self.reset_listening()
        if action == "smart_pause":
            is_speaking = self.tts.is_playing or self.tracker.snapshot().get("overall_state") == "speaking"
            if is_speaking:
                await self.cancel_active_task()
                self.paused = True
                if hasattr(self.stt, "set_muted"):
                    self.stt.set_muted(True)
                self.tracker.set_controls(paused=True)
                self.tracker.set_subtitle("Paused")
                self._set_state("paused", "Paused")
                return {"paused": True}
            action = "toggle_pause"
        if action == "toggle_pause":
            self.paused = not self.paused
            if self.paused:
                await self.cancel_active_task()
            if hasattr(self.stt, "set_muted"):
                self.stt.set_muted(self.paused)
            self.tracker.set_controls(paused=self.paused)
            self.tracker.set_subtitle("Paused" if self.paused else "")
            self._set_state("paused" if self.paused else "idle")
            if not self.paused:
                await self._earcon_if_enabled("listen")
            return {"paused": self.paused}
        if action == "toggle_tts":
            self.tts_enabled = not self.tts_enabled
            if not self.tts_enabled:
                self.tts.stop()
            self.tracker.set_controls(tts_enabled=self.tts_enabled)
            return {"tts_enabled": self.tts_enabled}
        if action == "stop_speech":
            self.tts.stop()
            return {"stopped": True}
        if action == "wake_listen":
            self.paused = False
            if hasattr(self.stt, "set_muted"):
                self.stt.set_muted(False)
            self.tracker.set_controls(paused=False)
            self.tracker.set_subtitle("")
            self._set_state("idle")
            await self._earcon_if_enabled("listen")
            return {"paused": False}
        if action == "sleep_mute":
            await self.cancel_active_task()
            self.paused = True
            if hasattr(self.stt, "set_muted"):
                self.stt.set_muted(True)
            self.tracker.set_controls(paused=True)
            self.tracker.set_subtitle("Paused")
            self._set_state("paused")
            return {"paused": True}
        return {"unknown_action": action}

    def _save_config(self) -> None:
        try:
            self.config_file.parent.mkdir(parents=True, exist_ok=True)
            self.config_file.write_text(yaml.safe_dump(self.config, sort_keys=False))
        except Exception as exc:
            logger.warning(f"Could not save config to {self.config_file}: {exc}")

    def get_public_config(self) -> dict[str, Any]:
        """Return safe UI config, models, shortcuts, macros, memory facts, and permissions."""
        import ApplicationServices as AS
        import Quartz

        qwen_cfg = self.config.get("ai", {}).get("engines", {}).get("qwen_local", {})
        gemini_cfg = self.config.get("ai", {}).get("engines", {}).get("gemini", {})
        gemini_engine = self.router.engines.get("gemini")
        tts_cfg = self.config.get("tts", {})
        return {
            "app_name": "Friday",
            "version": "2.0.0",
            "is_app_bundle": IS_APP_BUNDLE,
            "data_dir": str(DATA_DIR),
            "config_file": str(self.config_file),
            "shortcuts": {
                "invoke": self.shortcuts.get("invoke", "Option + Space"),
                "behavior": self.shortcuts.get("behavior", "toggle"),
                "cancel": self.shortcuts.get("cancel", "Escape"),
                "reset_listening": self.shortcuts.get("reset_listening", "Option + R"),
                "toggle_hud": self.shortcuts.get("toggle_hud", "Command + Shift + F"),
                "paste_last": self.shortcuts.get("paste_last", "Control + Command + V"),
            },
            "privacy": {
                "local_only": bool(self.router.privacy.local_only),
                "require_cloud_consent": bool(self.router.privacy.require_cloud_consent),
            },
            "models": {
                "stt": "Parakeet TDT 0.6B v3 (Local ONNX)",
                "local_model": qwen_cfg.get("model", "qwen3.5:4b"),
                "cloud_model": gemini_cfg.get("model", "gemini-3.8-flash"),
                "gemini_configured": bool(getattr(gemini_engine, "api_key", "")),
                "tts_engine": "kokoro" if self.tts.engine == "kokoro" else "macos_say",
                "kokoro_voice": tts_cfg.get("kokoro", {}).get("voice", "af_bella"),
                "quiet_confirmations": self.quiet_confirmations,
                "earcons": bool(self.tts.earcons),
            },
            "macros": self.macros,
            "memory": self.memory.get_all_facts(),
            "permissions": {
                "accessibility": bool(AS.AXIsProcessTrusted()),
                "screen_recording": bool(Quartz.CGPreflightScreenCaptureAccess()),
            },
            "integrations": {
                "gmail_configured": is_gmail_configured(),
                "gmail_secret_configured": bool(get_gmail_script_secret()),
                "gmail_script_url": get_gmail_script_url(),
            },
            "model_status": self.model_manager.status(),
        }

    async def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Persist and hot-apply shortcuts, models, voice settings, macros, and memory."""
        if isinstance(patch.get("shortcuts"), dict):
            sc = self.config.setdefault("shortcuts", {})
            for k in ("invoke", "behavior", "cancel", "reset_listening", "toggle_hud", "paste_last"):
                if k in patch["shortcuts"]:
                    sc[k] = str(patch["shortcuts"][k]).strip()
            self.shortcuts = dict(sc)
            self._save_config()
            if self.on_shortcuts_changed:
                try:
                    self.on_shortcuts_changed(self.shortcuts)
                except Exception as exc:
                    logger.warning(f"Shortcut reload error: {exc}")

        if "local_model" in patch and patch["local_model"]:
            model_name = str(patch["local_model"]).strip()
            self.config.setdefault("ai", {}).setdefault("engines", {}).setdefault("qwen_local", {})["model"] = model_name
            q_eng = self.router.engines.get("qwen_local")
            if q_eng is not None:
                q_eng.model = model_name
            with self.tracker._lock:
                self.tracker.model_name = model_name
                self.tracker._notify_locked()
            self._save_config()

        if isinstance(patch.get("privacy"), dict) and "local_only" in patch["privacy"]:
            val = bool(patch["privacy"]["local_only"])
            self.config.setdefault("privacy", {})["local_only"] = val
            self.router.set_local_only(val)
            self.tracker.set_controls(local_only=val)
            report = await self.router.health_report()
            self.tracker.set_health(report)
            self._save_config()

        if "tts_engine" in patch and patch["tts_engine"] in ("kokoro", "macos_say", "disabled"):
            eng = str(patch["tts_engine"])
            self.config.setdefault("tts", {})["engine"] = eng
            self.tts.engine = eng
            self.tts_enabled = eng != "disabled"
            self.tracker.set_controls(tts_enabled=self.tts_enabled)
            self._save_config()

        if "quiet_confirmations" in patch:
            val = bool(patch["quiet_confirmations"])
            self.quiet_confirmations = val
            self.config.setdefault("tts", {})["quiet_confirmations"] = val
            self._save_config()

        if "add_macro" in patch and isinstance(patch["add_macro"], dict):
            phrase = str(patch["add_macro"].get("phrase", "")).strip().lower()
            steps = patch["add_macro"].get("steps")
            if phrase and isinstance(steps, list) and steps:
                self.macros[phrase] = steps
                self.config.setdefault("macros", {})[phrase] = steps
                self._save_config()

        if "delete_macro" in patch:
            phrase = str(patch["delete_macro"]).strip().lower()
            self.macros.pop(phrase, None)
            if isinstance(self.config.get("macros"), dict):
                self.config["macros"].pop(phrase, None)
            self._save_config()

        if "remember" in patch and isinstance(patch["remember"], dict):
            k = str(patch["remember"].get("key", "")).strip()
            v = str(patch["remember"].get("value", "")).strip()
            if k and v:
                self.memory.remember(k, v)

        if "forget" in patch:
            self.memory.forget(str(patch["forget"]))

        if patch.get("refresh_health"):
            report = await self.router.health_report()
            self.tracker.set_health(report)

        if "gmail_script_url" in patch:
            _save_env_secret("GMAIL_SCRIPT_URL", str(patch.get("gmail_script_url") or "").strip())

        if "gmail_script_secret" in patch:
            _save_env_secret("GMAIL_SCRIPT_SECRET", str(patch.get("gmail_script_secret") or "").strip())

        return self.get_public_config()

    async def _download_models_bg(self, pack: str) -> None:
        def _on_upd(st: dict[str, Any]) -> None:
            self.tracker.set_model_status(st)

        st = await self.model_manager.download_pack(pack, on_update=_on_upd)
        self._refresh_model_paths()
        self.tracker.set_model_status(st)
        if st.get("stt_ready"):
            self._models_ready_event.set()
        if pack == "ollama":
            report = await self.router.health_report()
            self.tracker.set_health(report)

    async def perform_system_action(self, action: str) -> dict[str, Any]:
        """Handle desktop window / model downloads / macOS settings / clipboard UI buttons."""
        pack_map = {
            "download_models_all": "all",
            "download_models_stt": "stt",
            "download_models_tts": "tts",
            "pull_ollama_qwen": "ollama",
        }
        if action in pack_map:
            pack = pack_map[action]
            if self._download_task is None or self._download_task.done():
                self._download_task = asyncio.create_task(self._download_models_bg(pack))
            return {"downloading": True, "pack": pack, "model_status": self.model_manager.status()}

        if action == "open_ollama_download":
            subprocess.Popen(["open", "https://ollama.com/download/mac"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return {"opened": "ollama"}

        privacy_urls = {
            "open_privacy_mic": "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
            "open_privacy_accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
            "open_privacy_screen": "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
        }
        if action in privacy_urls:
            subprocess.Popen(["open", privacy_urls[action]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return {"opened": action}
        if action == "test_gmail":
            return await test_gmail_connection()
        if action == "generate_gmail_secret":
            sec = generate_gmail_passphrase()
            env_path = _save_env_secret("GMAIL_SCRIPT_SECRET", sec)
            await asyncio.to_thread(subprocess.run, ["pbcopy"], input=sec.encode(), timeout=3)
            return {"status": "success", "secret": sec, "env_file": str(env_path), "gmail_secret_configured": True}
        if action == "copy_gmail_script":
            src = get_apps_script_source()
            if src:
                await asyncio.to_thread(subprocess.run, ["pbcopy"], input=src.encode(), timeout=3)
            return {"copied": bool(src), "status": "success" if src else "error"}
        if action == "paste_clipboard":
            res = await asyncio.to_thread(subprocess.run, ["pbpaste"], capture_output=True, text=True, timeout=3)
            return {"status": "success", "text": (res.stdout or "").strip()}
        if action == "copy_last":
            snap = self.tracker.snapshot()
            txt = (snap.get("output") or snap.get("stream_preview") or "").strip()
            if txt:
                await asyncio.to_thread(subprocess.run, ["pbcopy"], input=txt.encode(), timeout=3)
            return {"copied": bool(txt), "text": txt}
        if self.on_system_action:
            res = self.on_system_action(action)
            return {"action": action, "result": res}
        return {"action": action}

    def _set_state(self, state: str, detail: str = "") -> None:
        if self.on_state_change:
            try:
                self.on_state_change(state, detail)
            except Exception:
                pass

    async def startup_checks(self, warmup: bool = True) -> None:
        logger.info("Running engine health checks...")
        report = await self.router.health_report()
        self.tracker.set_health(report)

        for engine_name, healthy in report.items():
            status = "✅ ready" if healthy else "❌ unavailable"
            logger.info(f"  {engine_name}: {status}")

        healthy_count = sum(1 for v in report.values() if v)
        if warmup and report.get("qwen_local"):
            asyncio.create_task(self.router.warmup_local())
        if warmup and self.tts.engine == "kokoro":
            asyncio.create_task(self.tts.warmup())

        if healthy_count == 0:
            logger.error("No AI engines available! Check Ollama / API keys.")
            if self.tts_enabled:
                await self.tts.speak("Warning: no AI engines are available.")
        else:
            logger.info(f"{healthy_count}/{len(report)} engines ready.")
            if self.tts_enabled:
                if self.tts.engine == "kokoro":
                    await self.tts.play_earcon("confirm")
                else:
                    await self.tts.speak(f"Friday ready. {healthy_count} engines online.")

    async def _run_action_step(self, action_name: str, params: dict) -> str:
        """Execute a single canonical action (including memory, smart_search, smart_note)."""
        cloud_approved = bool(params.get("cloud_approved", False))
        if action_name == "smart_search":
            return await self.router.smart_search(
                query=str(params.get("query", "")),
                browser=str(params.get("browser", "")),
            )
        if action_name == "smart_note":
            return await self.router.smart_note(
                topic=str(params.get("topic", "")),
                words=int(params.get("words", 250)),
                cloud_approved=cloud_approved,
            )
        if action_name == "study_file":
            return await self.router.study_file(
                file_query=str(params.get("file_query", "")),
                prompt=str(params.get("prompt", "Summarize the key points clearly.")),
                save_to_notes=bool(params.get("save_to_notes", False)),
                cloud_approved=cloud_approved,
            )
        if action_name == "ask_screen":
            return await self.router.ask_screen(
                prompt=str(params.get("prompt", "Explain what is currently on my screen.")),
                cloud_approved=cloud_approved,
            )
        if action_name == "summarize_webpage":
            return await self.router.summarize_webpage(
                prompt=str(params.get("prompt", "Summarize this webpage concisely.")),
                cloud_approved=cloud_approved,
            )
        if action_name == "morning_briefing":
            return await self.router.morning_briefing()
        if action_name == "smart_clipboard":
            return await self.router.smart_clipboard(
                instruction=str(params.get("instruction", "fix grammar")),
                rewrite=bool(params.get("rewrite", True)),
                cloud_approved=cloud_approved,
            )
        if action_name == "remember":
            k = str(params.get("key", ""))
            v = str(params.get("value", ""))
            if not k or not v:
                return "Tell me what to remember, e.g. remember my work email is..."
            self.memory.remember(k, v)
            return f"Remembered {k} is {v}."
        if action_name == "forget":
            k = str(params.get("key", ""))
            removed = self.memory.forget(k)
            return f"Forgot {k}." if removed else f"I didn't have {k} stored."
        if resolve_action_name(action_name) == "run_shell":
            return await execute_action("run_shell", {**params, "allow_shell": self.allow_shell})
        return await execute_action(action_name, params)

    @staticmethod
    def _strip_json_blocks(text: str) -> str:
        cleaned = re.sub(r"```(?:json)?\s*\{[\s\S]*?\}\s*```", "", text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    async def _speak_if_enabled(self, text: str) -> None:
        if not self.tts_enabled:
            return
        self._set_state("speaking")
        try:
            await self.tts.speak(text)
        except asyncio.CancelledError:
            self.tts.stop()
            raise

    async def _speak_stream_if_enabled(self, chunk_iter) -> str:
        if self.tts_enabled:
            self._set_state("speaking")
        try:
            return await self.tts.speak_stream(chunk_iter, enabled=self.tts_enabled)
        except asyncio.CancelledError:
            self.tts.stop()
            raise

    async def _remote_execute(self, command: str) -> str:
        """Handler for OpenClaw remote POST /execute requests."""
        return await self.process_voice_input(Transcription(text=command, source="openclaw-remote"))

    _FOCUS_SENSITIVE = {"snap_window", "ui_click", "ui_fill", "ui_inspect", "type_text", "window_control"}
    _OBSERVATION_ACTIONS = {"read_mail", "get_calendar", "file_search", "ui_inspect", "clipboard_ops", "system_info"}
    _TRIVIAL_ACK_ACTIONS = {
        "open_app", "close_app", "snap_window", "split_windows", "set_volume",
        "toggle_dark_mode", "toggle_wifi", "control_music", "window_control",
        "open_folder", "keep_awake", "cleanup_screenshots",
    }
    _DEFAULT_CONFIRM_ACTIONS = {
        "close_app", "close_window", "sleep_display", "lock_screen", "empty_trash", "eject_drives",
    }
    _YES_WORDS = {"yes", "yeah", "yep", "yup", "sure", "confirm", "do it", "go ahead", "ok", "okay", "proceed", "please do", "yes please", "quit"}
    _NO_WORDS = {"no", "nope", "cancel", "stop", "don't", "do not", "never mind", "nevermind", "abort", "stay", "stay open"}

    _SLEEP_QUIT_RE = re.compile(
        r"^(?:(?:ok|okay|alright|now|please|well|thanks|thank\s+you|hey\s+(?:friday|vox\s*pilot))[\s,]+)*"
        r"(?:(?:friday|vox\s*pilot)[\s,]+)?(?:go\s+to\s+sleep(?:[\s,]+(?:friday|vox\s*pilot))?|"
        r"(?:friday|vox\s*pilot)\s+sleep|quit\s+(?:friday|vox\s*pilot|the\s+ai)|"
        r"exit\s+(?:friday|vox\s*pilot|the\s+ai)|shut\s*down\s+(?:friday|vox\s*pilot|the\s+ai)|"
        r"stop\s+and\s+quit|quit\s+and\s+stop(?:\s+the\s+ai)?|goodbye(?:\s+(?:friday|vox\s*pilot))?|bye(?:\s+(?:friday|vox\s*pilot)))$",
        re.I,
    )
    _TRAILING_SLEEP_RE = re.compile(r"(?:^|[.!?]\s+|,\s*)(?:friday[\s,]+)?go\s+to\s+sleep\.?$", re.I)
    _SCREEN_FOLLOWUP_RE = re.compile(
        r"^(?:what\s+about\s+now|how\s+about\s+now|check\s+again|look\s+again|see\s+again|now\s+what)$",
        re.I,
    )

    @staticmethod
    def _norm_words(text: str) -> list[str]:
        return re.findall(r"[a-z0-9']+", (text or "").lower())

    def _is_self_echo(self, text: str) -> bool:
        """Suppress speaker feedback of Friday's own voice without blocking user barge-in."""
        in_speech = self.tts.is_playing or ((time.monotonic() - self.tts.last_speech_end) < 1.4)
        if not in_speech:
            return False
        words = self._norm_words(text)
        if not words:
            return False
        joined = " ".join(words)
        if joined in ("stop", "cancel", "pause", "wait", "shut up", "be quiet", "yes", "no"):
            return False
        spoken_words = self._norm_words(self.tts.recent_spoken_text)
        if not spoken_words:
            return False
        spoken_joined = " ".join(spoken_words)
        if len(words) >= 3 and joined in spoken_joined:
            return True
        if len(words) >= 4:
            spoken_bigrams = set(zip(spoken_words, spoken_words[1:]))
            cand_bigrams = list(zip(words, words[1:]))
            if cand_bigrams and (sum(1 for bg in cand_bigrams if bg in spoken_bigrams) / len(cand_bigrams)) >= 0.5:
                return True
        return False

    def _record_turn(self, user_text: str, assistant_text: str) -> None:
        if not assistant_text or is_error_response(assistant_text):
            return
        self.conversation.append({"role": "user", "content": user_text})
        self.conversation.append({"role": "assistant", "content": assistant_text})
        if len(self.conversation) > self.max_conversation_turns * 2:
            self.conversation = self.conversation[-self.max_conversation_turns * 2:]
        self.memory.add_turn("user", user_text, max_turns=self.max_conversation_turns)
        self.memory.add_turn("assistant", assistant_text, max_turns=self.max_conversation_turns)

    def _audit_action(self, action: str, risk: str, outcome: str, detail: str = "") -> None:
        try:
            self._audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                "ts": time.time(),
                "action": action,
                "risk": risk,
                "outcome": outcome,
                "detail": (detail or "")[:160],
            }
            with open(self._audit_log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    def _find_blocked_step(self, steps: list[dict]) -> str | None:
        for s in steps:
            act = resolve_action_name(str(s.get("action", "")))
            params = s.get("params") or {}
            if act == "run_shell":
                risk, _, reason = inspect_shell_command(
                    str(params.get("command", "")), allow_shell=self.allow_shell
                )
                if risk == "blocked":
                    self._audit_action(act, "blocked", "rejected", reason)
                    return reason
            elif get_action_risk(act, params, allow_shell=self.allow_shell) == "blocked":
                msg = f"Action '{act}' is blocked for safety."
                self._audit_action(act, "blocked", "rejected", msg)
                return msg
        return None

    def _requires_confirmation(self, steps: list[dict]) -> str | None:
        labels = {
            "empty_trash": "empty the Trash",
            "eject_drives": "eject all external drives",
            "lock_screen": "lock your screen",
            "sleep_display": "put your display to sleep",
            "close_app": "close that app",
            "close_window": "close the active window",
        }
        for s in steps:
            act = resolve_action_name(str(s.get("action", "")))
            params = s.get("params") or {}
            risk = get_action_risk(act, params, allow_shell=self.allow_shell)
            if act == "close_app" and ("close_app" in self.confirm_actions or risk != "safe"):
                target = str(params.get("app_name", "")).strip() or "that app"
                return f"close {target}"
            if act == "window_control":
                cmd_w = str(params.get("command", "")).lower().strip()
                if cmd_w in ("close", "close_window") and ("close_window" in self.confirm_actions or risk != "safe"):
                    return "close the active window"
                if cmd_w == "hide" and ("close_window" in self.confirm_actions or risk != "safe"):
                    return "hide the active window"
            if act == "toggle_wifi" and risk == "sensitive":
                return "turn Wi-Fi off"
            if act == "ui_click" and risk == "sensitive":
                target = str(params.get("target", "")).strip() or "that button"
                return f"click '{target}'"
            if act == "run_shell":
                _, _, reason = inspect_shell_command(str(params.get("command", "")), allow_shell=self.allow_shell)
                return reason
            if risk in ("destructive", "sensitive") or act in self.confirm_actions:
                return labels.get(act, act.replace("_", " "))
        return None

    async def _gate_steps(
        self,
        steps: list[dict],
        t0: float,
        engine_label: str = "safety",
    ) -> str | None:
        """Enforce blocked-action refusal and explicit confirmation before running steps."""
        blocked_reason = self._find_blocked_step(steps)
        if blocked_reason:
            msg = blocked_reason if blocked_reason.endswith(".") else f"{blocked_reason}."
            self.tracker.set_routing("Blocked", "safety_block", engine_label)
            self.tracker.set_actions_plan([])
            self.tracker.set_speaking(msg)
            await self._speak_if_enabled(msg)
            self.tracker.finish_run(msg, (time.monotonic() - t0) * 1000)
            self._set_state("idle", "Blocked unsafe command")
            return msg

        confirm_desc = self._requires_confirmation(steps)
        if confirm_desc:
            return await self._request_user_confirmation(
                kind="action_confirm",
                steps=steps,
                prompt_msg=f"Are you sure you want me to {confirm_desc}? Say yes or no.",
                t0=t0,
                engine_label=engine_label,
                intent_label="safety_confirm",
            )
        return None

    def _is_trivial_ack(self, action_names: list[str], output: str) -> bool:
        if not action_names:
            return False
        low = (output or "").lower()
        if any(w in low for w in ("couldn't", "could not", "failed", "error", "permission", "unknown", "invalid")):
            return False
        return all(a in self._TRIVIAL_ACK_ACTIONS for a in action_names)

    async def _earcon_if_enabled(self, kind: str = "done") -> None:
        if not self.tts_enabled or not self.tts.earcons:
            return
        if hasattr(self.stt, "set_muted"):
            self.stt.set_muted(True)
        try:
            await self.tts.play_earcon(kind)
        finally:
            if hasattr(self.stt, "set_muted"):
                await asyncio.sleep(0.12)
                self.stt.set_muted(False)

    async def _deliver_feedback(self, output: str, action_names: list[str], prose: str = "") -> None:
        if not self.tts_enabled:
            return
        if self.silent_on_action and action_names and not prose:
            return
        if self.quiet_confirmations and not prose and self._is_trivial_ack(action_names, output):
            await self._earcon_if_enabled("done")
            return
        self.tracker.set_speaking(output)
        await self._speak_if_enabled(output)

    async def _request_user_confirmation(
        self,
        *,
        kind: str,
        steps: list[dict],
        prompt_msg: str,
        t0: float,
        engine_label: str = "safety",
        intent_label: str = "confirm",
    ) -> str:
        self._pending_confirmation = {
            "type": kind,
            "steps": steps,
            "prompt": prompt_msg,
            "expires": time.monotonic() + 30.0,
        }
        self.tracker.set_pending_confirmation({"type": kind, "prompt": prompt_msg})
        self.tracker.set_routing("Confirm", intent_label, engine_label)
        self.tracker.set_actions_plan(steps)
        await self._earcon_if_enabled("confirm")
        self.tracker.set_speaking(prompt_msg)
        await self._speak_if_enabled(prompt_msg)
        self.tracker.finish_run(prompt_msg, (time.monotonic() - t0) * 1000)
        self._set_state("idle", "Confirmation required")
        return prompt_msg

    async def _check_cancelled(self) -> None:
        """Yield to the event loop and raise CancelledError if the task was aborted."""
        await asyncio.sleep(0)
        task = asyncio.current_task()
        if (task is not None and task.cancelling() > 0) or self._cancel_requested:
            raise asyncio.CancelledError()

    def _mark_cancelled_steps(
        self,
        steps: list[dict],
        from_offset: int,
        start_idx: int,
        in_flight_dispatched: bool = False,
    ) -> None:
        """Mark the interrupted step and all unstarted trailing steps as cancelled."""
        for i in range(from_offset, len(steps)):
            msg = (
                "Cancelled (OS action already dispatched — outcome may have completed)."
                if i == from_offset and in_flight_dispatched
                else "Cancelled."
            )
            self.tracker.update_action(start_idx + i, "error", msg)

    @staticmethod
    def _format_verification_failure(action_name: str, raw_result: str, ver: VerificationResult) -> str:
        """Return an honest failure message when post-action verification fails."""
        if is_action_error_result(raw_result):
            return raw_result
        detail = (ver.detail or "").strip()
        if not detail:
            return f"Verification failed for {action_name}."
        if detail.lower().startswith(("verification failed", "could not verify")):
            return detail
        return f"Verification failed for {action_name}: {detail}"

    async def _execute_steps(self, steps: list[dict], start_idx: int = 0) -> tuple[list[str], list[dict[str, str]]]:
        results: list[str] = []
        observations: list[dict[str, str]] = []
        completed_actions: list[str] = []
        prev_failed_open_app = False

        for offset, step in enumerate(steps):
            idx = start_idx + offset
            act = str(step.get("action", ""))
            canonical = resolve_action_name(act)
            params = dict(step.get("params") or {})
            risk = get_action_risk(act, params, allow_shell=self.allow_shell)

            try:
                await self._check_cancelled()
            except asyncio.CancelledError:
                if completed_actions:
                    self._cancel_dispatched_notes.append(f"already ran before cancel: {', '.join(completed_actions)}")
                self._mark_cancelled_steps(steps, offset, start_idx)
                self._audit_action(canonical, risk, "cancelled", "Cancelled before step")
                raise

            if prev_failed_open_app and canonical in self._FOCUS_SENSITIVE:
                skip_msg = f"Skipped {act} because open_app failed verification."
                self.tracker.update_action(idx, "error", skip_msg)
                self._audit_action(canonical, risk, "skipped", skip_msg)
                results.append(skip_msg)
                observations.append({"action": act, "result": skip_msg, "verified": "false"})
                prev_failed_open_app = False
                continue

            self.tracker.update_action(idx, "running")
            logger.info(f"├─ Action: {act}({params})")

            max_retries = get_action_retry_limit(canonical, params)
            attempts = 0
            res = ""
            ver = VerificationResult(verified=False, detail="Not executed")
            step_dispatched = False

            try:
                while True:
                    attempts += 1
                    step_dispatched = True
                    res = await self._run_action_step(act, params)
                    await self._check_cancelled()

                    ver = await verify_action_outcome(canonical, params, res)
                    await self._check_cancelled()

                    if ver.verified:
                        break
                    if max_retries > 0 and attempts <= max_retries and ver.retryable:
                        logger.warning(
                            f"├─ Verification failed for {act} ({ver.detail}); "
                            f"retrying safely ({attempts}/{max_retries})"
                        )
                        await asyncio.sleep(0.05)
                        await self._check_cancelled()
                        continue
                    break
            except CloudConsentRequired as exc:
                self.tracker.update_action(idx, "error", exc.description)
                exc.remaining_steps = [  # type: ignore[attr-defined]
                    {
                        "action": str(s.get("action", "")),
                        "params": (
                            {**dict(s.get("params") or {}), "cloud_approved": True}
                            if i == 0
                            else dict(s.get("params") or {})
                        ),
                    }
                    for i, s in enumerate(steps[offset:])
                ]
                raise
            except asyncio.CancelledError:
                if completed_actions:
                    self._cancel_dispatched_notes.append(f"already ran before cancel: {', '.join(completed_actions)}")
                if step_dispatched:
                    self._cancel_dispatched_notes.append(f"in-flight {canonical} was dispatched and may have completed")
                self._mark_cancelled_steps(steps, offset, start_idx, in_flight_dispatched=step_dispatched)
                self._audit_action(
                    canonical,
                    risk,
                    "cancelled",
                    "Cancelled after OS action dispatch" if step_dispatched else "Cancelled during step",
                )
                raise

            if ver.verified:
                completed_actions.append(canonical)
                reported = res
                self._audit_action(canonical, risk, "executed", reported)
                self.tracker.update_action(idx, "done", reported)
                prev_failed_open_app = False
            else:
                reported = self._format_verification_failure(act, res, ver)
                logger.warning(f"├─ Action verification failed: {act} -> {reported}")
                self._audit_action(canonical, risk, "verification_failed", reported)
                self.tracker.update_action(idx, "error", reported)
                prev_failed_open_app = canonical == "open_app"

            results.append(reported)
            observations.append({
                "action": act,
                "result": reported,
                "verified": "true" if ver.verified else "false",
            })
            if act in ("smart_search", "smart_note", "study_file", "ask_screen", "summarize_webpage", "morning_briefing", "smart_clipboard"):
                self.tracker.set_provider(self.router.last_provider, self.router.last_engine_name)
            if offset < len(steps) - 1:
                try:
                    await self._check_cancelled()
                    next_act = str(steps[offset + 1].get("action", ""))
                    if act == "open_app" and next_act in self._FOCUS_SENSITIVE and ver.verified:
                        await asyncio.sleep(0.15)
                        await self._check_cancelled()
                except asyncio.CancelledError:
                    if completed_actions:
                        self._cancel_dispatched_notes.append(
                            f"already ran before cancel: {', '.join(completed_actions)}"
                        )
                    self._mark_cancelled_steps(steps, offset + 1, start_idx)
                    raise
        return results, observations

    async def _execute_quit_friday(self, text: str, transcription: Transcription, t0: float) -> str:
        self._quit_requested = True
        self.tts.stop()
        if hasattr(self.stt, "set_muted"):
            self.stt.set_muted(True)
        self.stt.stop()
        msg = "Going to sleep. Goodbye."
        self.tracker.set_routing("Meta", "quit_sleep", "meta")
        self.tracker.set_speaking(msg)
        await self._speak_if_enabled(msg)
        self.tracker.finish_run(msg, (time.monotonic() - t0) * 1000)
        self._set_state("paused", msg)
        return msg

    async def process_voice_input(self, transcription: Transcription) -> str:
        """Process a single voice command end-to-end."""
        text = transcription.text.strip()
        if not text:
            return ""

        if self.paused:
            return "Paused."

        # Barge-in: stop any ongoing speech immediately
        self.tts.stop()
        self._cancel_dispatched_notes = []
        self._set_state("thinking", text)

        t0 = time.monotonic()
        ctx = get_active_app_context()
        active_app = ctx.get("app", "")
        self.tracker.start_command(
            text=text,
            source=transcription.source,
            active_app=active_app,
            stt_ms=transcription.decode_ms,
        )
        logger.info(f"┌─ Input ({transcription.source}, app={active_app or 'unknown'}): \"{text}\"")
        try:
            return await self._process_voice_input_core(transcription, text, t0, active_app, ctx)
        except asyncio.CancelledError:
            self.tts.stop()
            cancel_active_subprocesses()
            notes = list(dict.fromkeys(self._cancel_dispatched_notes))
            cancel_msg = f"Cancelled ({'; '.join(notes)})." if notes else "Cancelled."
            self.tracker.finish_run(cancel_msg, (time.monotonic() - t0) * 1000, error=True)
            self._set_state("paused" if self.paused else "idle", "Cancelled")
            raise

    async def _process_voice_input_core(
        self,
        transcription: Transcription,
        text: str,
        t0: float,
        active_app: str,
        ctx: dict[str, str],
    ) -> str:
        lower = clean_utterance(text).lower()

        # ── 0. Pending safety / cloud consent / sleep confirmation ─
        if self._pending_confirmation:
            pending = self._pending_confirmation
            self._pending_confirmation = None
            self.tracker.set_pending_confirmation(None)
            if time.monotonic() <= pending["expires"]:
                if lower in self._YES_WORDS:
                    if pending.get("type") == "quit_friday":
                        return await self._execute_quit_friday(text, transcription, t0)
                    steps = pending["steps"]
                    b_reason = self._find_blocked_step(steps)
                    if b_reason:
                        msg = b_reason if b_reason.endswith(".") else f"{b_reason}."
                        self.tracker.set_speaking(msg)
                        await self._speak_if_enabled(msg)
                        self.tracker.finish_run(msg, (time.monotonic() - t0) * 1000)
                        self._set_state("idle", "Blocked")
                        return msg
                    self.tracker.set_routing("Confirmed", "confirm", "qwen_local")
                    self.tracker.set_actions_plan(steps)
                    try:
                        results, _ = await self._execute_steps(steps)
                    except CloudConsentRequired as exc:
                        return await self._request_user_confirmation(
                            kind="cloud_consent",
                            steps=getattr(exc, "remaining_steps", []),
                            prompt_msg=f"Cloud AI permission is still needed to {exc.description}. Say yes or no.",
                            t0=t0,
                            engine_label="privacy",
                            intent_label="cloud_consent",
                        )
                    output = "\n".join(results)
                    total_ms = (time.monotonic() - t0) * 1000
                    self._record_turn(text, output)
                    await self._deliver_feedback(output, [s["action"] for s in steps])
                    self.tracker.finish_run(output, total_ms, [s["action"] for s in steps])
                    self._set_state("idle", text)
                    return output
                if lower in self._NO_WORDS:
                    p_type = pending.get("type")
                    for s in pending.get("steps", []):
                        self._audit_action(str(s.get("action", "")), "sensitive", "denied", "User cancelled")
                    msg = (
                        "Staying open."
                        if p_type == "quit_friday"
                        else ("Keeping everything local. Cancelled." if p_type == "cloud_consent" else "Cancelled.")
                    )
                    self.tracker.set_provider("local", "qwen_local")
                    self.tracker.set_speaking(msg)
                    await self._speak_if_enabled(msg)
                    self.tracker.finish_run(msg, (time.monotonic() - t0) * 1000)
                    self._set_state("idle", text)
                    return msg

        # Guard goodbye / sleep phrases so they NEVER close the Mac display or apps directly
        if self._SLEEP_QUIT_RE.match(lower) or (
            self._TRAILING_SLEEP_RE.search(lower) and not re.search(r"\b(?:don't|do\s+not|allow|prevent)\b", lower)
        ):
            return await self._request_user_confirmation(
                kind="quit_friday",
                steps=[],
                prompt_msg="Should I close Friday and go to sleep? Say yes or no.",
                t0=t0,
                engine_label="meta",
                intent_label="quit_sleep_confirm",
            )

        # Passively remember personal facts stated naturally in speech
        self.memory.extract_and_save_implicit_facts(text)

        # ── 1. Built-in meta commands ────────────────────────────
        if lower in ("stop", "cancel", "shut up", "be quiet"):
            self.tts.stop()
            self.tracker.finish_run("Stopped.", (time.monotonic() - t0) * 1000)
            self._set_state("idle", text)
            return "Stopped."
        if lower in ("clear history", "forget everything", "new conversation"):
            self.conversation.clear()
            self.memory.clear_conversation()
            self.tracker.set_speaking("Conversation cleared.")
            await self._speak_if_enabled("Conversation cleared.")
            self.tracker.finish_run("Conversation cleared.", (time.monotonic() - t0) * 1000)
            self._set_state("idle", text)
            return "Conversation cleared."
        if lower in ("status", "health check"):
            report = await self.router.health_report()
            self.tracker.set_health(report)
            lines = [f"{k}: {'online' if v else 'offline'}" for k, v in report.items()]
            msg = "Engine status: " + ", ".join(lines)
            self.tracker.set_speaking(msg)
            await self._speak_if_enabled(msg)
            self.tracker.finish_run(msg, (time.monotonic() - t0) * 1000)
            self._set_state("idle", text)
            return msg

        # ── 2. Custom Voice Macros ───────────────────────────────
        if lower in self.macros:
            macro_steps = [
                {"action": resolve_action_name(str(s.get("action", ""))), "params": dict(s.get("params", {}) or {})}
                for s in self.macros[lower]
            ]
            gated = await self._gate_steps(macro_steps, t0, engine_label="macro")
            if gated is not None:
                return gated
            self.tracker.set_routing("Macro", f"macro:{lower}", "macro")
            self.tracker.set_actions_plan(macro_steps)
            try:
                results, _ = await self._execute_steps(macro_steps)
            except CloudConsentRequired as exc:
                return await self._request_user_confirmation(
                    kind="cloud_consent",
                    steps=getattr(exc, "remaining_steps", macro_steps),
                    prompt_msg=f"Local AI could not complete this alone. Should I {exc.description}? Say yes or no.",
                    t0=t0,
                    engine_label="privacy",
                    intent_label="cloud_consent",
                )
            output = "\n".join(results)
            total_ms = (time.monotonic() - t0) * 1000
            logger.info(f"└─ Macro total: {total_ms:.1f}ms")
            act_names = [s["action"] for s in macro_steps]
            self._record_turn(text, output)
            self.history.log({
                "timestamp": time.time(),
                "input": text,
                "intent": f"macro:{lower}",
                "engine": "macro",
                "output": output[:500],
                "latency_ms": total_ms,
                "actions": act_names,
            })
            await self._deliver_feedback(output, act_names)
            self.tracker.finish_run(output, total_ms, act_names)
            self._set_state("idle", text)
            return output

        # ── 3. Fast deterministic matcher + compound splitter ────
        fast_steps = match_compound(text, active_app=active_app)
        if not fast_steps and self._last_visual_action == "ask_screen" and self._SCREEN_FOLLOWUP_RE.match(lower):
            fast_steps = [FastAction("ask_screen", {"prompt": f"Check my screen again: {text}"})]
        if fast_steps:
            step_dicts = [{"action": resolve_action_name(s.action), "params": s.params} for s in fast_steps]
            gated = await self._gate_steps(step_dicts, t0, engine_label="fast_matcher")
            if gated is not None:
                return gated

            self.tracker.set_routing("FastMatcher", "fast_match", "fast_matcher", route_ms=(time.monotonic() - t0) * 1000)
            self.tracker.set_actions_plan(step_dicts)
            try:
                results, _ = await self._execute_steps(step_dicts)
            except CloudConsentRequired as exc:
                return await self._request_user_confirmation(
                    kind="cloud_consent",
                    steps=getattr(exc, "remaining_steps", step_dicts),
                    prompt_msg=f"Local AI could not complete this alone. Should I {exc.description}? Say yes or no.",
                    t0=t0,
                    engine_label="privacy",
                    intent_label="cloud_consent",
                )
            output = "\n".join(results)
            total_ms = (time.monotonic() - t0) * 1000
            logger.info(f"└─ Fast path total: {total_ms:.1f}ms")

            act_names = [s.action for s in fast_steps]
            self._last_visual_action = next((a for a in act_names if a in ("ask_screen", "study_file")), "")
            self._record_turn(text, output)
            self.history.log({
                "timestamp": time.time(),
                "input": text,
                "intent": "fast_match",
                "engine": "fast_matcher",
                "output": output[:500],
                "latency_ms": total_ms,
                "actions": act_names,
            })

            await self._deliver_feedback(output, act_names)
            self.tracker.finish_run(output, total_ms, act_names)
            self._set_state("idle", text)
            return output

        # ── 4. Smart AI Router (+ Streaming Q&A & ReAct Tool Loop) ─
        intent = await self.router.classify_intent(text)
        qa_mode = is_streamable_qa(text, intent)
        predicted_engine = self.router.get_engine_for_intent(intent, raw_text=text)
        will_use_cloud = isinstance(predicted_engine, GeminiEngine) and not self.router.privacy.local_only

        # Never auto-upload conversation memory or user memory facts to cloud AI
        conv_history = (
            self.conversation
            if (not will_use_cloud and needs_conversation_history(text, qa_mode))
            else None
        )

        # Keep user text first (static-to-dynamic ordering) and inject local memory ONLY for local inference
        context_suffix_parts: list[str] = []
        if not will_use_cloud:
            if not qa_mode and active_app:
                win = ctx.get("window", "")
                context_suffix_parts.append(f"[Active app: {active_app}" + (f" — {win}" if win else "") + "]")
            mem_facts = self.memory.format_facts_for_prompt(query=text)
            if mem_facts and (qa_mode or "remember" in lower or "my " in lower or "who am" in lower):
                context_suffix_parts.append(mem_facts.strip())

        enriched_prompt = (
            f"{text}\n" + "\n".join(context_suffix_parts)
            if context_suffix_parts
            else text
        )

        # Stream conversational Q&A directly to TTS sentence-by-sentence (<1s first audio)
        if qa_mode:
            intent, stream_engine, stream_iter = await self.router.route_stream(
                enriched_prompt, text, conv_history
            )
            self.tracker.set_routing("Stream Q&A", intent, stream_engine, active=True)
            self.tracker.set_actions_plan([])
            logger.info(f"├─ Stream Q&A: intent={intent} engine={stream_engine}")

            async def _tracked_stream():
                async for ch in stream_iter:
                    self.tracker.append_stream_token(ch)
                    yield ch

            self.tracker.set_speaking("")
            output = await self._speak_stream_if_enabled(_tracked_stream())
            self.tracker.set_provider(self.router.last_provider, self.router.last_engine_name)
            total_ms = (time.monotonic() - t0) * 1000
            logger.info(f"└─ Total (streamed): {total_ms:.0f}ms")

            self._record_turn(text, output)
            self.history.log({
                "timestamp": time.time(),
                "input": text,
                "intent": intent,
                "engine": self.router.last_engine_name or stream_engine,
                "output": output[:500],
                "latency_ms": total_ms,
                "actions": [],
            })
            self.tracker.finish_run(output, total_ms, [])
            self._set_state("idle", text)
            return output

        target_engine = predicted_engine.name
        self.tracker.set_routing("AI Router", intent, target_engine, active=True)
        try:
            intent, response = await self.router.route(enriched_prompt, conv_history, raw_text=text)
        except CloudConsentRequired as exc:
            return await self._request_user_confirmation(
                kind="cloud_consent",
                steps=[],
                prompt_msg=f"This request involves {exc.description}. Cloud consent required — keeping local.",
                t0=t0,
                engine_label="privacy",
                intent_label="cloud_consent",
            )
        self.tracker.set_routing("AI Router", intent, response.engine_name, route_ms=response.latency_ms, active=False)
        logger.info(
            f"├─ Intent: {intent}  Engine: {response.engine_name}  "
            f"Latency: {response.latency_ms:.0f}ms"
        )

        def _extract_steps(tool_calls) -> list[dict]:
            items = []
            for tc in tool_calls:
                canonical = resolve_action_name(tc.name)
                params = dict(tc.arguments)
                if "params" in params and isinstance(params.get("params"), dict):
                    params = params["params"]
                if "action" in params:
                    params = {k: v for k, v in params.items() if k != "action"}
                items.append({"action": canonical, "params": params})
            return items

        all_steps = _extract_steps(response.tool_calls)
        gated = await self._gate_steps(all_steps, t0, engine_label=response.engine_name)
        if gated is not None:
            return gated

        self.tracker.set_actions_plan(all_steps)
        action_results: list[str] = []
        observations: list[dict[str, str]] = []
        if all_steps:
            try:
                action_results, observations = await self._execute_steps(all_steps, start_idx=0)
            except CloudConsentRequired as exc:
                return await self._request_user_confirmation(
                    kind="cloud_consent",
                    steps=getattr(exc, "remaining_steps", all_steps),
                    prompt_msg=f"Local AI could not complete this alone. Should I {exc.description}? Say yes or no.",
                    t0=t0,
                    engine_label="privacy",
                    intent_label="cloud_consent",
                )

        prose = self._strip_json_blocks(response.text)

        # Bounded ReAct Observe -> Think -> Act loop when an inspection tool ran
        if observations and any(o["action"] in self._OBSERVATION_ACTIONS for o in observations):
            for _hop in range(2):
                self.tracker.set_routing("ReAct Synthesis", intent, self.router.default_engine_name, active=True)
                follow = await self.router.react_followup(text, observations, conv_history)
                follow_steps = _extract_steps(follow.tool_calls)
                if follow_steps:
                    b_reason = self._find_blocked_step(follow_steps)
                    if b_reason:
                        prose = b_reason if b_reason.endswith(".") else f"{b_reason}."
                        break
                    c_desc = self._requires_confirmation(follow_steps)
                    if c_desc:
                        self._pending_confirmation = {
                            "type": "action_confirm",
                            "steps": follow_steps,
                            "prompt": f"I found the details. Should I also {c_desc}? Say yes or no.",
                            "expires": time.monotonic() + 30.0,
                        }
                        self.tracker.set_pending_confirmation({
                            "type": "action_confirm",
                            "prompt": f"I found the details. Should I also {c_desc}?",
                        })
                        prose = f"I found the details. Should I also {c_desc}? Say yes or no."
                        break
                    start_i = len(all_steps)
                    all_steps.extend(follow_steps)
                    self.tracker.set_actions_plan(all_steps)
                    for i in range(start_i):
                        self.tracker.update_action(i, "done")
                    try:
                        more_res, more_obs = await self._execute_steps(follow_steps, start_idx=start_i)
                    except CloudConsentRequired as exc:
                        return await self._request_user_confirmation(
                            kind="cloud_consent",
                            steps=getattr(exc, "remaining_steps", follow_steps),
                            prompt_msg=f"Local AI could not complete this alone. Should I {exc.description}? Say yes or no.",
                            t0=t0,
                            engine_label="privacy",
                            intent_label="cloud_consent",
                        )
                    action_results.extend(more_res)
                    observations.extend(more_obs)
                else:
                    synth = self._strip_json_blocks(follow.text)
                    if synth and not is_error_response(synth, follow.model):
                        prose = synth
                    break

        has_failed_step = any(o.get("verified") == "false" for o in observations)
        if has_failed_step and action_results:
            output = "\n".join(action_results)
            prose = ""
        elif prose:
            output = prose
        elif action_results:
            output = "\n".join(action_results)
        else:
            output = response.text

        total_ms = (time.monotonic() - t0) * 1000
        logger.info(f"└─ Total: {total_ms:.0f}ms")

        act_names = [s["action"] for s in all_steps]
        self._last_visual_action = next((a for a in act_names if a in ("ask_screen", "study_file")), "")
        if output and not has_failed_step and not is_error_response(output, response.model):
            self._record_turn(text, output)

        self.history.log({
            "timestamp": time.time(),
            "input": text,
            "intent": intent,
            "engine": response.engine_name,
            "output": output[:500],
            "latency_ms": total_ms,
            "actions": act_names,
        })

        await self._deliver_feedback(output, act_names, prose=prose)
        self.tracker.finish_run(output, total_ms, act_names)
        self._set_state("idle", text)
        return output

    async def run_interactive(self) -> None:
        await self.startup_checks()
        await self.dashboard.start()
        self.tracker.set_listening_ready()
        print("\n🎤 Friday v2 Interactive Mode (type commands, 'quit' to exit)\n")

        try:
            while True:
                try:
                    text = await asyncio.to_thread(input, "🎤 > ")
                except (EOFError, KeyboardInterrupt):
                    break

                if text.lower() in ("quit", "exit", "bye"):
                    await self._speak_if_enabled("Goodbye!")
                    break

                output = await self.process_voice_input(Transcription(text=text, source="keyboard"))
                print(f"🤖 {output}\n")
                if self._quit_requested:
                    break
        finally:
            await self.dashboard.stop()
            await self.router.close()

    async def run_voice_loop(self) -> None:
        # Bind HTTP dashboard immediately so Friday.app opens its window without waiting on Ollama/network checks
        await self.dashboard.start()
        self.webhook_port = self.dashboard.port
        self._running = True

        if IS_APP_BUNDLE and not (subprocess.run(["pgrep", "-x", "ollama"], capture_output=True).returncode == 0):
            subprocess.Popen(["open", "-g", "-a", "Ollama"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            await asyncio.sleep(1.5)

        if self.stt_engine_name == "hush_hook" and self.manage_hush:
            os.environ["FRIDAY_WEBHOOK_PORT"] = str(self.webhook_port)
            self._hush_managed_active = self.hush_manager.enable_voxpilot_mode()
            atexit.register(self._restore_hush_on_exit)
        elif self.stt_engine_name != "hush_hook" and self.hush_manager.backup_path.exists():
            # Restore Hush back to normal paste mode when switching to hands-free direct_mic
            self.hush_manager.restore_normal_mode(restart=True)

        await self.startup_checks()

        # Wait cleanly in Setup Mode on first launch if speech models aren't downloaded yet
        if isinstance(self.stt, DirectMicBridge):
            ok, msg = self.stt.check_requirements()
            if not ok:
                logger.info(f"Speech models missing ({msg}) — awaiting one-click setup download in dashboard.")
                self.tracker.set_setup_needed()
                self.tracker.set_model_status(self.model_manager.status())
                self._set_state("setup")
                self._models_ready_event.clear()
                while not self._quit_requested and not self._models_ready_event.is_set():
                    ok_now, _ = self.stt.check_requirements()
                    if ok_now:
                        break
                    await asyncio.sleep(0.5)
                if self._quit_requested:
                    await self.dashboard.stop()
                    await self.router.close()
                    self.stop()
                    return

        self.tracker.set_listening_ready()
        self._set_state("idle")

        if self.stt_engine_name == "hush_hook":
            mode_hint = "Hold Fn to speak via Hush (non-pasting mode)"
        elif self.stt_engine_name == "direct_mic":
            mode_hint = "Hands-free live mic (speak & pause ~0.45s to trigger)"
        else:
            mode_hint = f"STT mode: {self.stt_engine_name}"
        logger.info(f"Voice loop active — {mode_hint}")
        print("\n╔══════════════════════════════════════════════════════════╗")
        print(f"║  🎤 Friday v2 Active — {mode_hint:<33} ║")
        print("║  Say 'go to sleep' or use Menu Bar to stop/quit         ║")
        print("╚══════════════════════════════════════════════════════════╝\n")

        async def _run_guarded_command(trans: Transcription) -> None:
            try:
                output = await self.process_voice_input(trans)
                print(f"🤖 {output}\n")
            except asyncio.CancelledError:
                self.tts.stop()
                raise
            except Exception as exc:
                logger.error(f"Processing error: {exc}", exc_info=True)
                self.tracker.finish_run(str(exc), 0.0, error=True)
                self._set_state("idle")
                await self._speak_if_enabled("Sorry, something went wrong.")

        try:
            async for transcription in self.stt.stream():
                if transcription.timestamp <= self._last_reset_wall_ts:
                    logger.info(f"Ignored pre-reset transcription: {transcription.text[:60]}")
                    continue
                if self._is_self_echo(transcription.text):
                    logger.debug(f"Ignored speaker echo: {transcription.text[:60]}")
                    continue
                if self._active_cmd_task and not self._active_cmd_task.done():
                    await self.cancel_active_task()
                self._active_cmd_task = asyncio.create_task(_run_guarded_command(transcription))
        finally:
            if self._active_cmd_task and not self._active_cmd_task.done():
                try:
                    if self._quit_requested:
                        await self._active_cmd_task
                    else:
                        self._active_cmd_task.cancel()
                        await self._active_cmd_task
                except (asyncio.CancelledError, Exception):
                    pass
            await self.dashboard.stop()
            await self.router.close()
            self.stop()
            if self._quit_requested and self.on_quit_requested:
                try:
                    self.on_quit_requested()
                except Exception:
                    pass

    def _restore_hush_on_exit(self) -> None:
        if self._hush_managed_active:
            self._hush_managed_active = False
            self.hush_manager.restore_normal_mode(restart=True)

    def stop(self) -> None:
        self._running = False
        self.stt.stop()
        self.tts.stop()
        self._restore_hush_on_exit()
        logger.info("Friday stopped.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Friday v2 — Mac Voice AI Assistant",
    )
    parser.add_argument("--interactive", "-i", action="store_true", help="Text input mode")
    parser.add_argument("--menubar", "-m", action="store_true", help="Run with native macOS App / Menu Bar UI")
    parser.add_argument("--no-window", action="store_true", help="Run menu bar & floating pill without opening main window initially")
    parser.add_argument("--health", action="store_true", help="Run health checks and exit")
    parser.add_argument("--list-actions", action="store_true", help="List available Mac actions")
    parser.add_argument("--no-tts", action="store_true", help="Disable spoken TTS responses")
    parser.add_argument("--no-hush-manage", action="store_true", help="Do not auto-modify Hush paste_method")
    parser.add_argument("--restore-hush", action="store_true", help="Restore Hush normal paste mode and exit")
    parser.add_argument("--config", "-c", default="./config/settings.yaml", help="Path to config file")
    parser.add_argument("--engine", choices=["qwen_local", "gemini", "openclaw"], help="Force a specific AI engine")

    args = parser.parse_args()

    if args.list_actions:
        print(f"Available actions ({len(list_actions())}):")
        for name in list_actions():
            print(f"  • {name}")
        return

    if args.restore_hush:
        mgr = HushManager(
            hook_script_path=BASE_DIR / "hush_hook.sh",
            backup_path=DATA_DIR / "config" / ".hush_backup.json",
        )
        ok = mgr.restore_normal_mode(restart=True)
        print("✅ Hush restored to normal paste mode." if ok else "ℹ️ No backup found; Hush unchanged.")
        return

    pilot = Friday(
        config_path=args.config,
        manage_hush=False if args.no_hush_manage else None,
    )

    if args.no_tts:
        pilot.tts_enabled = False

    if args.engine:
        pilot.router.default_engine_name = args.engine
        for intent in pilot.router.intent_to_engine:
            pilot.router.intent_to_engine[intent] = args.engine

    def signal_handler(sig, frame):
        print("\n👋 Shutting down Friday...")
        pilot._quit_requested = True
        pilot.stop()
        if pilot.on_quit_requested:
            try:
                pilot.on_quit_requested()
                return
            except Exception:
                pass
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    if args.health:
        async def _check() -> None:
            try:
                await pilot.startup_checks(warmup=False)
            finally:
                await pilot.router.close()
        asyncio.run(_check())
    elif args.interactive:
        asyncio.run(pilot.run_interactive())
    elif args.menubar:
        from menubar_app import FridayMenuBar
        FridayMenuBar(pilot, open_window_on_start=not args.no_window).start()
    else:
        asyncio.run(pilot.run_voice_loop())


VoxPilot = Friday

if __name__ == "__main__":
    main()
