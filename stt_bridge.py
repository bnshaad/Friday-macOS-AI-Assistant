"""
STT Bridges for Friday — Zero active-window pollution.

Supported modes:
  1. hush_hook (default): Configures Hush with paste_method="external_script"
     so Hush NEVER types/pastes into active text fields while Friday runs.
     Receives transcriptions via local webhook + Hush history.db watcher,
     and restores Hush's original paste_method on shutdown.
  2. direct_mic: Captures audio directly from MacBook microphone via
     sounddevice + sherpa-onnx + Silero VAD + Parakeet ONNX (no Hush needed).
  3. webhook: Standalone HTTP listener at http://127.0.0.1:9876/transcribe.
  4. clipboard: Legacy clipboard monitor (fallback only).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import queue
import sqlite3
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable

from aiohttp import web

logger = logging.getLogger("friday.stt")

HUSH_SUPPORT_DIR = Path.home() / "Library" / "Application Support" / "com.hush.software"
HUSH_SETTINGS_PATH = HUSH_SUPPORT_DIR / "settings_store.json"
HUSH_HISTORY_DB = HUSH_SUPPORT_DIR / "history.db"


@dataclass
class Transcription:
    """A single transcribed utterance."""
    text: str
    timestamp: float = field(default_factory=time.time)
    source: str = "hush"
    confidence: float = 1.0
    decode_ms: float | None = None


class HushManager:
    """
    Safely switches Hush between normal dictation (ctrl_v) and
    VoxPilot external_script mode so Hush does NOT type into active text fields.
    """

    def __init__(self, hook_script_path: Path, backup_path: Path) -> None:
        self.hook_script_path = hook_script_path.resolve()
        self.backup_path = backup_path.resolve()
        self._active = False

    def is_hush_installed(self) -> bool:
        return Path("/Applications/Hush.app").exists() and HUSH_SETTINGS_PATH.exists()

    def _is_hush_running(self) -> bool:
        res = subprocess.run(["pgrep", "-x", "hush"], capture_output=True)
        return res.returncode == 0

    def _restart_hush(self) -> None:
        was_running = self._is_hush_running()
        if was_running:
            subprocess.run(["killall", "hush"], capture_output=True)
            time.sleep(0.6)
        subprocess.run(["open", "-g", "-a", "Hush"], capture_output=True)
        time.sleep(0.8)

    def enable_voxpilot_mode(self) -> bool:
        """Switch Hush to external_script mode so it stops pasting into apps."""
        if not self.is_hush_installed():
            logger.warning("Hush settings not found — skipping Hush configuration.")
            return False

        self.hook_script_path.chmod(0o755)
        with open(HUSH_SETTINGS_PATH) as f:
            data = json.load(f)

        settings = data.setdefault("settings", {})

        # Save original settings only if a backup isn't already waiting to restore
        if not self.backup_path.exists():
            self.backup_path.parent.mkdir(parents=True, exist_ok=True)
            backup = {
                "paste_method": settings.get("paste_method", "ctrl_v"),
                "external_script_path": settings.get("external_script_path"),
                "clipboard_handling": settings.get("clipboard_handling", "dont_modify"),
                "custom_words": settings.get("custom_words", []),
            }
            with open(self.backup_path, "w") as f:
                json.dump(backup, f, indent=2)

        vox_words = [
            "Friday", "Antigravity", "Codex", "Google Chrome",
            "ChatGPT", "Terminal", "Gemini", "Ollama", "Qwen", "Safari",
        ]
        existing_words = [w for w in (settings.get("custom_words") or []) if w != "OpenClaw"]
        merged_words = list(dict.fromkeys(existing_words + vox_words))

        needs_restart = (
            settings.get("paste_method") != "external_script"
            or settings.get("external_script_path") != str(self.hook_script_path)
            or settings.get("clipboard_handling") != "dont_modify"
            or settings.get("custom_words") != merged_words
            or not self._is_hush_running()
        )

        if needs_restart:
            if self._is_hush_running():
                subprocess.run(["killall", "hush"], capture_output=True)
                time.sleep(0.6)

            # Re-read in case Hush flushed on quit
            with open(HUSH_SETTINGS_PATH) as f:
                data = json.load(f)
            settings = data.setdefault("settings", {})
            settings["paste_method"] = "external_script"
            settings["external_script_path"] = str(self.hook_script_path)
            settings["clipboard_handling"] = "dont_modify"
            settings["custom_words"] = merged_words

            with open(HUSH_SETTINGS_PATH, "w") as f:
                json.dump(data, f, indent=2)

            subprocess.run(["open", "-g", "-a", "Hush"], capture_output=True)
            time.sleep(0.8)
            logger.info("Hush switched to external_script mode (active text fields protected).")
        else:
            logger.info("Hush already in external_script mode.")

        self._active = True
        return True

    def restore_normal_mode(self, restart: bool = True) -> bool:
        """Restore Hush's original paste_method when VoxPilot exits."""
        if not self.backup_path.exists() or not HUSH_SETTINGS_PATH.exists():
            return False

        try:
            with open(self.backup_path) as f:
                backup = json.load(f)

            was_running = self._is_hush_running()
            if was_running:
                subprocess.run(["killall", "hush"], capture_output=True)
                time.sleep(0.6)

            with open(HUSH_SETTINGS_PATH) as f:
                data = json.load(f)
            settings = data.setdefault("settings", {})
            settings["paste_method"] = backup.get("paste_method", "ctrl_v")
            settings["external_script_path"] = backup.get("external_script_path")
            settings["clipboard_handling"] = backup.get("clipboard_handling", "dont_modify")
            if "custom_words" in backup:
                settings["custom_words"] = backup["custom_words"]

            with open(HUSH_SETTINGS_PATH, "w") as f:
                json.dump(data, f, indent=2)

            self.backup_path.unlink(missing_ok=True)
            self._active = False

            if restart and was_running:
                subprocess.run(["open", "-g", "-a", "Hush"], capture_output=True)

            logger.info(f"Restored Hush paste_method={settings['paste_method']}.")
            return True
        except Exception as exc:
            logger.error(f"Failed to restore Hush settings: {exc}")
            return False


class HushHookBridge:
    """
    Receives Hush transcriptions via local webhook + history.db watcher.
    Zero clipboard tampering and zero active-window typing.
    """

    def __init__(
        self,
        webhook_port: int = 9876,
        poll_interval_ms: int = 150,
        min_length: int = 2,
        execute_handler: Callable[[str], Awaitable[str]] | None = None,
        external_server: bool = False,
    ) -> None:
        self.webhook_port = webhook_port
        self.poll_interval = poll_interval_ms / 1000.0
        self.min_length = min_length
        self.execute_handler = execute_handler
        self.external_server = external_server
        self._queue: asyncio.Queue[Transcription] = asyncio.Queue()
        self._last_db_id = self._get_latest_db_id()
        self._last_seen_text = ""
        self._last_seen_time = 0.0
        self._running = False
        self._runner: web.AppRunner | None = None
        self._callbacks: list[Callable[[Transcription], None]] = []

    @staticmethod
    def _get_latest_db_id() -> int:
        if not HUSH_HISTORY_DB.exists():
            return 0
        try:
            conn = sqlite3.connect(f"file:{HUSH_HISTORY_DB}?mode=ro", uri=True)
            row = conn.execute("SELECT COALESCE(MAX(id), 0) FROM transcription_history").fetchone()
            conn.close()
            return int(row[0]) if row else 0
        except Exception:
            return 0

    def _fetch_new_db_rows(self) -> list[tuple[int, str]]:
        if not HUSH_HISTORY_DB.exists():
            return []
        try:
            conn = sqlite3.connect(f"file:{HUSH_HISTORY_DB}?mode=ro", uri=True)
            rows = conn.execute(
                "SELECT id, COALESCE(NULLIF(post_processed_text, ''), transcription_text) "
                "FROM transcription_history WHERE id > ? ORDER BY id ASC",
                (self._last_db_id,),
            ).fetchall()
            conn.close()
            return [(int(r[0]), str(r[1] or "").strip()) for r in rows]
        except Exception as exc:
            logger.debug(f"history.db read skipped: {exc}")
            return []

    async def _emit_if_new(self, text: str, source: str) -> None:
        cleaned = text.strip()
        if len(cleaned) < self.min_length:
            return
        now = time.monotonic()
        # Deduplicate when both webhook and history.db report the same utterance
        if cleaned == self._last_seen_text and (now - self._last_seen_time) < 2.5:
            return
        self._last_seen_text = cleaned
        self._last_seen_time = now
        logger.info(f"Transcribed ({source}): {cleaned[:80]}")
        await self._queue.put(Transcription(text=cleaned, source=source))

    async def _handle_webhook(self, request: web.Request) -> web.Response:
        text = ""
        if "json" in (request.content_type or "").lower():
            try:
                data = await request.json()
                text = str(data.get("text", "")).strip()
            except Exception:
                text = (await request.text()).strip()
        else:
            text = (await request.text()).strip()

        if text:
            # Advance DB cursor too so poll doesn't re-emit the same utterance
            self._last_db_id = max(self._last_db_id, self._get_latest_db_id())
            await self._emit_if_new(text, "hush-hook")
        else:
            # Hook fired without text payload — immediately pull from history.db
            for row_id, row_text in self._fetch_new_db_rows():
                self._last_db_id = row_id
                await self._emit_if_new(row_text, "hush-db")

        return web.json_response({"ok": True})

    async def _handle_execute(self, request: web.Request) -> web.Response:
        """Remote command endpoint for OpenClaw (POST /execute {"command": "..."})."""
        if not self.execute_handler:
            return web.json_response({"ok": False, "error": "No execute handler"}, status=501)
        try:
            data = await request.json()
            cmd = str(data.get("command", "")).strip()
        except Exception:
            cmd = (await request.text()).strip()
        if not cmd:
            return web.json_response({"ok": False, "error": "Missing command"}, status=400)
        output = await self.execute_handler(cmd)
        return web.json_response({"ok": True, "command": cmd, "output": output})

    async def _start_server(self) -> None:
        app = web.Application()
        app.router.add_post("/transcribe", self._handle_webhook)
        app.router.add_post("/execute", self._handle_execute)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(
            self._runner, "127.0.0.1", self.webhook_port, reuse_address=True
        )
        await site.start()
        logger.info(f"STT webhook listening on http://127.0.0.1:{self.webhook_port}/transcribe")

    async def _db_poll_loop(self) -> None:
        while self._running:
            for row_id, row_text in self._fetch_new_db_rows():
                self._last_db_id = row_id
                await self._emit_if_new(row_text, "hush-db")
            await asyncio.sleep(self.poll_interval)

    async def stream(self) -> AsyncIterator[Transcription]:
        self._running = True
        self._last_db_id = self._get_latest_db_id()
        if not self.external_server:
            await self._start_server()
        poll_task = asyncio.create_task(self._db_poll_loop())

        try:
            while self._running:
                try:
                    t = await asyncio.wait_for(self._queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                yield t
                for cb in self._callbacks:
                    try:
                        cb(t)
                    except Exception as exc:
                        logger.error(f"STT callback error: {exc}")
        finally:
            poll_task.cancel()
            if self._runner:
                await self._runner.cleanup()

    def reset_listening(self) -> None:
        self._last_seen_text = ""
        self._last_db_id = self._get_latest_db_id()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except Exception:
                break

    def on_transcription(self, callback: Callable[[Transcription], None]) -> None:
        self._callbacks.append(callback)

    def stop(self) -> None:
        self._running = False


class DirectMicBridge:
    """
    Direct microphone capture using sounddevice + sherpa-onnx + Silero VAD + Parakeet ONNX.
    Captures pre-roll audio via a circular ring buffer and decodes off the event loop
    so pauses reliably trigger live actions without clipping word onsets.
    """

    def __init__(self, config: dict, on_vad_change: Callable[[bool], None] | None = None) -> None:
        self.config = config
        self.on_vad_change = on_vad_change
        self._running = False
        self._muted = False
        self._reset_needed = False
        self._discard_epoch = 0
        self._audio_queue: queue.Queue | None = None
        self._callbacks: list[Callable[[Transcription], None]] = []

    def _drain_audio_queue(self) -> None:
        if self._audio_queue is not None:
            while True:
                try:
                    self._audio_queue.get_nowait()
                except queue.Empty:
                    break

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        if muted:
            self._discard_epoch += 1
        self._reset_needed = True
        self._drain_audio_queue()

    def reset_listening(self) -> None:
        """Discard buffered/unwanted audio, reset VAD, and keep listening live."""
        self._discard_epoch += 1
        self._reset_needed = True
        self._drain_audio_queue()

    def check_requirements(self) -> tuple[bool, str]:
        try:
            import sounddevice  # noqa: F401
            import sherpa_onnx  # noqa: F401
            import numpy  # noqa: F401
        except Exception as exc:
            return False, (
                f"Direct mic dependencies missing ({exc}). "
                "Install with: brew install portaudio && pip install sounddevice sherpa-onnx numpy"
            )

        required = ["silero_vad_model", "tokens", "encoder", "decoder", "joiner"]
        missing = [
            k for k in required
            if not self.config.get(k) or not Path(os.path.expanduser(self.config[k])).exists()
        ]
        if missing:
            return False, f"Direct mic model files missing in config: {', '.join(missing)}"
        return True, "ok"

    @staticmethod
    def _prepare_segment(
        ring_buf: "list[float]",
        ring_base: int,
        seg_start: int,
        seg_samples: "list[float]",
        pre_roll_samples: int,
        post_roll_samples: int,
    ):
        import numpy as np

        if ring_buf:
            rel_lo = max(0, (seg_start - pre_roll_samples) - ring_base)
            rel_hi = min(len(ring_buf), (seg_start + len(seg_samples) + post_roll_samples) - ring_base)
            if rel_hi > rel_lo:
                arr = np.asarray(ring_buf[rel_lo:rel_hi], dtype=np.float32)
            else:
                arr = np.asarray(seg_samples, dtype=np.float32)
        else:
            arr = np.asarray(seg_samples, dtype=np.float32)

        if len(arr) == 0:
            return None

        # Pad subtle silence margins if segment sits flush against ring boundary
        pad = int(0.15 * 16000)
        arr = np.pad(arr, (pad, pad))

        rms = float(np.sqrt(np.mean(arr * arr)))
        if rms < 0.0015:
            return None

        peak = float(np.max(np.abs(arr)))
        if 0.015 < peak < 0.5:
            arr = np.clip(arr * (0.5 / peak), -1.0, 1.0)
        return arr

    @staticmethod
    def _decode_segment(recognizer, sample_rate: int, audio_arr) -> str:
        stream = recognizer.create_stream()
        stream.accept_waveform(sample_rate, audio_arr)
        recognizer.decode_stream(stream)
        return stream.result.text.strip()

    async def stream(self) -> AsyncIterator[Transcription]:
        ok, msg = self.check_requirements()
        if not ok:
            raise RuntimeError(msg)

        import sounddevice as sd
        import sherpa_onnx

        sample_rate = 16000
        cfg = self.config
        pre_roll_samples = int(float(cfg.get("pre_roll_ms", 350)) / 1000.0 * sample_rate)
        post_roll_samples = int(float(cfg.get("post_roll_ms", 200)) / 1000.0 * sample_rate)
        max_ring_samples = 35 * sample_rate

        recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=os.path.expanduser(cfg["encoder"]),
            decoder=os.path.expanduser(cfg["decoder"]),
            joiner=os.path.expanduser(cfg["joiner"]),
            tokens=os.path.expanduser(cfg["tokens"]),
            num_threads=int(cfg.get("num_threads", 4)),
            provider="cpu",
            model_type="nemo_transducer",
        )

        vad_config = sherpa_onnx.VadModelConfig()
        vad_config.silero_vad.model = os.path.expanduser(cfg["silero_vad_model"])
        vad_config.silero_vad.threshold = float(cfg.get("vad_threshold", 0.42))
        vad_config.silero_vad.min_silence_duration = float(cfg.get("min_silence_duration", 0.45))
        vad_config.silero_vad.min_speech_duration = float(cfg.get("min_speech_duration", 0.15))
        vad_config.silero_vad.max_speech_duration = float(cfg.get("max_speech_duration", 15.0))
        vad_config.sample_rate = sample_rate
        vad = sherpa_onnx.VoiceActivityDetector(config=vad_config, buffer_size_in_seconds=30)

        audio_queue: queue.Queue = queue.Queue()
        self._audio_queue = audio_queue
        ring_buf: list[float] = []
        ring_base = 0
        was_speaking = False

        def _notify_vad(speaking: bool) -> None:
            if self.on_vad_change:
                try:
                    self.on_vad_change(speaking)
                except Exception:
                    pass

        def audio_callback(indata, frames, time_info, status):
            if not self._muted:
                audio_queue.put(indata.copy().reshape(-1))

        self._running = True
        logger.info(
            "Direct mic stream active (Silero VAD threshold=%.2f, pause=%.2fs, pre-roll=%dms)...",
            vad_config.silero_vad.threshold,
            vad_config.silero_vad.min_silence_duration,
            int(cfg.get("pre_roll_ms", 350)),
        )

        with sd.InputStream(
            channels=1, samplerate=sample_rate, blocksize=512, dtype="float32", callback=audio_callback
        ):
            while self._running:
                if self._reset_needed:
                    self._reset_needed = False
                    vad.reset()
                    while not vad.empty():
                        vad.pop()
                    ring_buf.clear()
                    ring_base = 0
                    if was_speaking:
                        was_speaking = False
                        _notify_vad(False)

                try:
                    samples = await asyncio.to_thread(audio_queue.get, True, 0.1)
                except queue.Empty:
                    continue

                if self._muted:
                    continue

                chunk_list = samples.tolist()
                ring_buf.extend(chunk_list)
                if len(ring_buf) > max_ring_samples:
                    drop = len(ring_buf) - max_ring_samples
                    del ring_buf[:drop]
                    ring_base += drop

                vad.accept_waveform(chunk_list)
                now_speaking = bool(vad.is_speech_detected())
                if now_speaking != was_speaking:
                    was_speaking = now_speaking
                    _notify_vad(now_speaking)

                while not vad.empty():
                    if self._reset_needed or self._muted:
                        break
                    epoch = self._discard_epoch
                    front = vad.front
                    seg_start = int(front.start)
                    seg_samples = list(front.samples)
                    vad.pop()
                    if was_speaking:
                        was_speaking = False
                        _notify_vad(False)

                    audio_arr = self._prepare_segment(
                        ring_buf, ring_base, seg_start, seg_samples,
                        pre_roll_samples, post_roll_samples,
                    )
                    if audio_arr is None:
                        continue

                    t_dec = time.monotonic()
                    text = await asyncio.to_thread(
                        self._decode_segment, recognizer, sample_rate, audio_arr
                    )
                    if self._reset_needed or self._muted or epoch != self._discard_epoch:
                        logger.info("Discarded buffered speech segment after listening reset")
                        continue
                    decode_ms = (time.monotonic() - t_dec) * 1000
                    if text:
                        logger.info(f"Transcribed (direct-mic, {decode_ms:.0f}ms): {text[:80]}")
                        t = Transcription(text=text, source="direct-mic", decode_ms=decode_ms)
                        yield t
                        for cb in self._callbacks:
                            try:
                                cb(t)
                            except Exception as exc:
                                logger.error(f"STT callback error: {exc}")

    def on_transcription(self, callback: Callable[[Transcription], None]) -> None:
        self._callbacks.append(callback)

    def stop(self) -> None:
        self._running = False


class ClipboardSTTBridge:
    """Legacy fallback clipboard monitor (not recommended — Hush pastes into active apps)."""

    def __init__(self, poll_interval_ms: int = 100, timeout_seconds: int = 30, min_length: int = 2):
        self.poll_interval = poll_interval_ms / 1000.0
        self.timeout = timeout_seconds
        self.min_length = min_length
        self._last_clipboard = ""
        self._running = False
        self._callbacks: list[Callable[[Transcription], None]] = []

    @staticmethod
    def _get_clipboard() -> str:
        try:
            res = subprocess.run(["pbpaste"], capture_output=True, text=True, timeout=2)
            return res.stdout.strip()
        except Exception:
            return ""

    async def stream(self) -> AsyncIterator[Transcription]:
        self._running = True
        self._last_clipboard = self._get_clipboard()
        while self._running:
            await asyncio.sleep(self.poll_interval)
            current = self._get_clipboard()
            if current != self._last_clipboard and len(current) >= self.min_length:
                self._last_clipboard = current
                yield Transcription(text=current, source="clipboard")

    def on_transcription(self, callback: Callable[[Transcription], None]) -> None:
        self._callbacks.append(callback)

    def stop(self) -> None:
        self._running = False
