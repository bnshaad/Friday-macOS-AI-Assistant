"""
TTS Output — Streaming sentence-by-sentence speech, optional Kokoro ONNX, and instant barge-in.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable

logger = logging.getLogger("friday.tts")


_EARCON_SOUNDS = {
    "ack": "/System/Library/Sounds/Pop.aiff",
    "done": "/System/Library/Sounds/Pop.aiff",
    "confirm": "/System/Library/Sounds/Glass.aiff",
    "error": "/System/Library/Sounds/Basso.aiff",
    "listen": "/System/Library/Sounds/Tink.aiff",
}


class MacTTS:
    """Text-to-speech supporting neural Kokoro ONNX, macOS `say`, streaming sentences, and earcons."""

    def __init__(
        self,
        voice: str = "Samantha",
        rate: int = 195,
        engine: str = "macos_say",
        kokoro_config: dict[str, Any] | None = None,
        earcons: bool = True,
        on_subtitle: Callable[[str], None] | None = None,
    ):
        self.voice = voice
        self.rate = rate
        self.engine = engine
        self.kokoro_config = kokoro_config or {}
        self.earcons = earcons
        self.on_subtitle = on_subtitle
        self._kokoro = None
        self._process: subprocess.Popen | None = None
        self._earcon_process: subprocess.Popen | None = None
        self._cancelled = False
        self.is_playing = False
        self.recent_spoken_text = ""
        self.last_speech_end = 0.0

    async def warmup(self) -> None:
        """Pre-load neural Kokoro ONNX weights at startup so sentence #1 plays immediately."""
        if self.engine == "kokoro":
            ok = await asyncio.to_thread(self._init_kokoro)
            if ok:
                logger.info("Pre-warmed Kokoro ONNX neural TTS.")

    async def play_earcon(self, kind: str = "done") -> None:
        """Play a brief macOS system earcon chime (~100ms) for subtle assistant feedback."""
        if not self.earcons:
            return
        sound = _EARCON_SOUNDS.get(kind, _EARCON_SOUNDS["done"])
        if not Path(sound).exists():
            return
        proc: subprocess.Popen | None = None
        try:
            proc = subprocess.Popen(
                ["afplay", sound],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._earcon_process = proc
            await asyncio.to_thread(proc.wait)
        except asyncio.CancelledError:
            self._terminate_process(proc)
            raise
        except Exception:
            pass
        finally:
            if self._earcon_process is proc:
                self._earcon_process = None

    def _init_kokoro(self) -> bool:
        if self._kokoro is not None:
            return True
        base_dir = Path(__file__).resolve().parent
        model = Path(os.path.expanduser(self.kokoro_config.get("model_path", "")))
        voices = Path(os.path.expanduser(self.kokoro_config.get("voices_path", "")))
        if not model.is_absolute() and not model.exists():
            model = base_dir / model
        if not voices.is_absolute() and not voices.exists():
            voices = base_dir / voices
        if not model.exists() or not voices.exists():
            return False
        try:
            from kokoro_onnx import Kokoro
            self._kokoro = Kokoro(str(model), str(voices))
            logger.info("Kokoro ONNX TTS initialized.")
            return True
        except Exception as exc:
            logger.warning(f"Kokoro unavailable ({exc}) — falling back to macOS say.")
            return False

    def _clean_for_speech(self, text: str) -> str:
        """Remove thinking tags, JSON blocks, code blocks, and markdown."""
        text = re.sub(r"<think>[\s\S]*?</think>", "", text)
        text = re.sub(r"```[\s\S]*?```", "", text)
        text = re.sub(r"`[^`]+`", "", text)
        text = re.sub(r"\{[^{}]*\}", "", text)
        text = re.sub(r"[*_~#>]+", "", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 600:
            text = text[:600] + "..."
        return text

    def _emit_subtitle(self, text: str) -> None:
        if self.on_subtitle is not None:
            try:
                self.on_subtitle(text)
            except Exception:
                pass

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [p.strip() for p in parts if p.strip()]

    @staticmethod
    def _split_subtitle_cues(sentence: str, max_chars: int = 84) -> list[str]:
        clean = re.sub(r"\s+", " ", (sentence or "")).strip()
        if not clean:
            return []
        if len(clean) <= max_chars:
            return [clean]

        words = clean.split()
        n_chunks = max(1, math.ceil(len(clean) / max_chars))
        ideal = math.ceil(len(clean) / n_chunks)
        cues: list[str] = []
        cur: list[str] = []
        cur_len = 0

        for word in words:
            added = len(word) + (1 if cur else 0)
            if cur and (cur_len + added > max_chars or (len(cues) < n_chunks - 1 and cur_len >= ideal)):
                cues.append(" ".join(cur))
                cur = [word]
                cur_len = len(word)
            else:
                cur.append(word)
                cur_len += added

        if cur:
            cues.append(" ".join(cur))
        return cues

    async def _play_timed_subtitles(self, sentence: str, duration_sec: float) -> None:
        cues = self._split_subtitle_cues(sentence, max_chars=84)
        if not cues:
            return
        total_weight = sum(max(1, len(c)) for c in cues)
        dur = max(0.25, float(duration_sec))
        for idx, cue in enumerate(cues):
            if self._cancelled:
                return
            self._emit_subtitle(cue)
            if idx < len(cues) - 1:
                slice_sec = dur * (max(1, len(cue)) / total_weight)
                await asyncio.sleep(max(0.18, slice_sec * 0.92))

    async def _speak_sentence_kokoro(self, sentence: str) -> bool:
        if not self._init_kokoro():
            return False
        import soundfile as sf
        voice_name = self.kokoro_config.get("voice", "af_bella")
        speed = float(self.kokoro_config.get("speed", 1.0))
        samples, sample_rate = await asyncio.to_thread(
            self._kokoro.create, sentence, voice=voice_name, speed=speed, lang="en-us"
        )
        if self._cancelled:
            return True
        duration_sec = (len(samples) / float(sample_rate)) if sample_rate else 1.5
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        sub_task: asyncio.Task[None] | None = None
        proc: subprocess.Popen | None = None
        try:
            sf.write(tmp_path, samples, sample_rate)
            if self._cancelled:
                return True
            proc = subprocess.Popen(["afplay", tmp_path])
            self._process = proc
            sub_task = asyncio.create_task(self._play_timed_subtitles(sentence, duration_sec))
            await asyncio.to_thread(proc.wait)
        except asyncio.CancelledError:
            self._terminate_process(proc)
            self.stop()
            raise
        finally:
            if self._process is proc:
                self._process = None
            if sub_task and not sub_task.done():
                sub_task.cancel()
                try:
                    await sub_task
                except asyncio.CancelledError:
                    pass
            Path(tmp_path).unlink(missing_ok=True)
        return True

    async def _speak_sentence_say(self, sentence: str) -> None:
        if self._cancelled:
            return
        words = max(1, len(sentence.split()))
        wps = max(1.8, (self.rate / 60.0) * 0.92)
        duration_sec = max(0.45, words / wps)
        proc = subprocess.Popen(
            ["say", "-v", self.voice, "-r", str(self.rate), sentence],
        )
        self._process = proc
        sub_task = asyncio.create_task(self._play_timed_subtitles(sentence, duration_sec))
        try:
            await asyncio.to_thread(proc.wait)
        except asyncio.CancelledError:
            self._terminate_process(proc)
            self.stop()
            raise
        finally:
            if self._process is proc:
                self._process = None
            if sub_task and not sub_task.done():
                sub_task.cancel()
                try:
                    await sub_task
                except asyncio.CancelledError:
                    pass

    def _append_recent_spoken(self, sentence: str) -> None:
        combined = f"{self.recent_spoken_text} {sentence}".strip()
        if len(combined) > 700:
            combined = combined[-700:]
        self.recent_spoken_text = combined

    async def speak(self, text: str) -> None:
        """Speak text sentence-by-sentence with instant barge-in support."""
        clean = self._clean_for_speech(text)
        if not clean:
            return

        self.stop()
        self._cancelled = False
        self.is_playing = True
        self.recent_spoken_text = ""
        sentences = self._split_sentences(clean)

        try:
            for sentence in sentences:
                if self._cancelled:
                    break
                self._append_recent_spoken(sentence)
                await self._play_sentence(sentence)
        except asyncio.CancelledError:
            self.stop()
            raise
        finally:
            self.is_playing = False
            self.last_speech_end = time.monotonic()
            self._emit_subtitle("")

    async def _play_sentence(self, sentence: str) -> None:
        if self._cancelled or not sentence:
            return
        if self.engine == "kokoro":
            used = await self._speak_sentence_kokoro(sentence)
            if used:
                return
        await self._speak_sentence_say(sentence)

    async def speak_stream(self, chunk_iter: AsyncIterator[str], enabled: bool = True) -> str:
        """
        Consume an async stream of LLM text chunks, split into sentences on the fly,
        and speak sentence N while sentence N+1 is still being generated.
        Returns the full cleaned response text.
        """
        if not enabled:
            parts: list[str] = []
            async for chunk in chunk_iter:
                parts.append(chunk)
            return self._clean_for_speech("".join(parts))

        self.stop()
        self._cancelled = False
        self.is_playing = True
        self.recent_spoken_text = ""
        sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()
        collected: list[str] = []

        async def _producer() -> None:
            buf = ""
            try:
                async for chunk in chunk_iter:
                    if self._cancelled:
                        break
                    collected.append(chunk)
                    buf += chunk
                    while True:
                        m = re.search(r"([.!?]+(?:\s+|$)|\n+)", buf)
                        if not m:
                            break
                        end = m.end()
                        candidate = buf[:end].strip()
                        rest = buf[end:]
                        # Avoid splitting tiny abbreviations unless newline or end
                        if len(candidate) >= 12 or "\n" in m.group(0):
                            cleaned = self._clean_for_speech(candidate)
                            if cleaned:
                                await sentence_queue.put(cleaned)
                            buf = rest
                        else:
                            break
                tail = self._clean_for_speech(buf)
                if tail and not self._cancelled:
                    await sentence_queue.put(tail)
            finally:
                await sentence_queue.put(None)

        producer_task = asyncio.create_task(_producer())
        try:
            while True:
                sentence = await sentence_queue.get()
                if sentence is None or self._cancelled:
                    break
                self._append_recent_spoken(sentence)
                await self._play_sentence(sentence)
        except asyncio.CancelledError:
            self.stop()
            raise
        finally:
            self.is_playing = False
            self.last_speech_end = time.monotonic()
            if not producer_task.done():
                producer_task.cancel()
                try:
                    await producer_task
                except asyncio.CancelledError:
                    pass
            aclose = getattr(chunk_iter, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception:
                    pass
            self._emit_subtitle("")

        return self._clean_for_speech("".join(collected))

    @staticmethod
    def _terminate_process(proc: subprocess.Popen | None) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is not None:
                return
            proc.terminate()
            try:
                proc.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                if proc.poll() is None:
                    proc.kill()
                    try:
                        proc.wait(timeout=0.25)
                    except Exception:
                        pass
        except Exception:
            pass

    def stop(self) -> None:
        """Instant barge-in: stop current speech immediately."""
        proc = self._process
        earcon_proc = self._earcon_process
        proc_running = False
        earcon_running = False
        if proc is not None:
            try:
                proc_running = proc.poll() is None
            except Exception:
                proc_running = False
        if earcon_proc is not None:
            try:
                earcon_running = earcon_proc.poll() is None
            except Exception:
                earcon_running = False
        was_active = self.is_playing or proc_running or earcon_running
        self._cancelled = True
        self.is_playing = False
        self._process = None
        self._earcon_process = None
        if proc is not None and proc_running:
            self._terminate_process(proc)
        if earcon_proc is not None and earcon_running:
            self._terminate_process(earcon_proc)
        if was_active:
            self.last_speech_end = time.monotonic()
            still_running = False
            for tracked in (proc, earcon_proc):
                if tracked is not None:
                    try:
                        if tracked.poll() is None:
                            still_running = True
                    except Exception:
                        still_running = True
            if still_running:
                subprocess.run(["killall", "say", "afplay"], capture_output=True)
        self._emit_subtitle("")

    @staticmethod
    def list_voices() -> list[str]:
        result = subprocess.run(
            ["say", "-v", "?"], capture_output=True, text=True, timeout=5,
        )
        voices = []
        for line in result.stdout.splitlines():
            parts = line.split()
            if parts:
                voices.append(parts[0])
        return voices
