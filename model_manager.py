"""
On-demand verified model manager & downloader for Friday GitHub releases.

Resolves models from either:
  1. BASE_DIR/models (dev checkout or offline-bundled app)
  2. DATA_DIR/models (~/Library/Application Support/Friday/models)

Streams Parakeet TDT 0.6B v3, Silero VAD, Kokoro ONNX, and Ollama pulls
with SHA-256 checksum verification and live progress callbacks.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

import aiohttp

logger = logging.getLogger("friday.models")

STT_FILES: list[dict[str, str]] = [
    {
        "rel": "models/silero_vad.onnx",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
        "sha256": "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
    },
    {
        "rel": "models/parakeet/tokens.txt",
        "url": "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/tokens.txt",
        "sha256": "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
    },
    {
        "rel": "models/parakeet/joiner.int8.onnx",
        "url": "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/joiner.int8.onnx",
        "sha256": "cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98",
    },
    {
        "rel": "models/parakeet/decoder.int8.onnx",
        "url": "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/decoder.int8.onnx",
        "sha256": "0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5",
    },
    {
        "rel": "models/parakeet/encoder.int8.onnx",
        "url": "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/encoder.int8.onnx",
        "sha256": "1afbe69c1ffdabee94755f42e4daf1d93549131a3da11356bda84fcef0f2c479",
    },
]

TTS_FILES: list[dict[str, str]] = [
    {
        "rel": "models/kokoro-v1.0.fp16.onnx",
        "url": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.fp16.onnx",
        "sha256": "c1610a859f3bdea01107e73e50100685af38fff88f5cd8e5c56df109ec880204",
    },
    {
        "rel": "models/voices-v1.0.bin",
        "url": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
        "sha256": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
    },
]


class ModelManager:
    """Manages local/downloaded AI model paths and SHA-256 verified downloads."""

    def __init__(self, base_dir: Path, data_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.data_dir = Path(data_dir)
        self._lock = asyncio.Lock()
        self.state: dict[str, Any] = {
            "downloading": False,
            "pack": "",
            "current_file": "",
            "file_index": 0,
            "file_count": 0,
            "bytes_done": 0,
            "bytes_total": 0,
            "pct": 0,
            "error": "",
        }

    def resolve_path(self, raw_rel: str) -> Path:
        """Prefer existing bundled/local file in BASE_DIR, otherwise use writable DATA_DIR."""
        clean = str(raw_rel).lstrip("./")
        p_raw = Path(str(raw_rel))
        if p_raw.is_absolute():
            return p_raw
        bundled = self.base_dir / clean
        if bundled.is_file():
            return bundled
        return self.data_dir / clean

    def is_stt_ready(self) -> bool:
        return all(
            (self.resolve_path(spec["rel"]).is_file() and self.resolve_path(spec["rel"]).stat().st_size > 0)
            for spec in STT_FILES
        )

    def is_tts_ready(self) -> bool:
        return all(
            (self.resolve_path(spec["rel"]).is_file() and self.resolve_path(spec["rel"]).stat().st_size > 0)
            for spec in TTS_FILES
        )

    @staticmethod
    def is_ollama_installed() -> bool:
        return bool(shutil.which("ollama") or Path("/Applications/Ollama.app").exists())

    def status(self) -> dict[str, Any]:
        return {
            "stt_ready": self.is_stt_ready(),
            "tts_ready": self.is_tts_ready(),
            "ollama_installed": self.is_ollama_installed(),
            "models_dir": str(self.data_dir / "models"),
            **self.state,
        }

    async def download_pack(
        self,
        pack: str = "all",
        on_update: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Download missing model files into DATA_DIR/models with SHA-256 verification."""
        if self._lock.locked():
            return self.status()

        async with self._lock:
            specs: list[dict[str, str]] = []
            if pack in ("all", "stt"):
                specs.extend([s for s in STT_FILES if not self.resolve_path(s["rel"]).is_file()])
            if pack in ("all", "tts"):
                specs.extend([s for s in TTS_FILES if not self.resolve_path(s["rel"]).is_file()])

            self.state.update({
                "downloading": True,
                "pack": pack,
                "current_file": "",
                "file_index": 0,
                "file_count": len(specs),
                "bytes_done": 0,
                "bytes_total": 0,
                "pct": 0,
                "error": "",
            })
            if on_update:
                on_update(self.status())

            try:
                if specs:
                    timeout = aiohttp.ClientTimeout(total=None, sock_connect=20, sock_read=120)
                    async with aiohttp.ClientSession(timeout=timeout) as session:
                        for idx, spec in enumerate(specs, start=1):
                            dest = self.data_dir / spec["rel"]
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            part = dest.with_suffix(dest.suffix + ".part")

                            self.state.update({
                                "current_file": Path(spec["rel"]).name,
                                "file_index": idx,
                                "bytes_done": 0,
                                "bytes_total": 0,
                                "pct": 0,
                            })
                            if on_update:
                                on_update(self.status())

                            for attempt in range(3):
                                try:
                                    existing = part.stat().st_size if part.exists() else 0
                                    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
                                    async with session.get(spec["url"], headers=headers, allow_redirects=True) as resp:
                                        if resp.status == 416:
                                            part.unlink(missing_ok=True)
                                            raise aiohttp.ClientError("Range not satisfiable; restarting cleanly")
                                        if existing > 0 and resp.status == 206:
                                            mode = "ab"
                                            done = existing
                                            total = existing + int(resp.headers.get("Content-Length") or 0)
                                        elif resp.status in (200, 206):
                                            mode = "wb"
                                            done = 0
                                            total = int(resp.headers.get("Content-Length") or 0)
                                        else:
                                            raise RuntimeError(f"HTTP {resp.status} downloading {Path(spec['rel']).name}")

                                        self.state["bytes_total"] = total
                                        self.state["bytes_done"] = done
                                        self.state["pct"] = int((done / total) * 100) if total > 0 else 0
                                        last_notify = done
                                        with open(part, mode) as fh:
                                            async for chunk in resp.content.iter_chunked(65536):
                                                fh.write(chunk)
                                                done += len(chunk)
                                                self.state["bytes_done"] = done
                                                pct = int((done / total) * 100) if total > 0 else 0
                                                self.state["pct"] = pct
                                                if on_update and (done - last_notify >= 1024 * 1024 or done == total):
                                                    last_notify = done
                                                    on_update(self.status())
                                    break
                                except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as retry_exc:
                                    if attempt >= 2:
                                        raise retry_exc
                                    logger.warning(f"Retry {attempt + 1}/2 for {Path(spec['rel']).name}: {retry_exc}")
                                    await asyncio.sleep(1.5 * (attempt + 1))

                            hasher = hashlib.sha256()
                            with open(part, "rb") as fh:
                                while True:
                                    blk = fh.read(1024 * 1024)
                                    if not blk:
                                        break
                                    hasher.update(blk)
                            digest = hasher.hexdigest()
                            if spec.get("sha256") and digest != spec["sha256"]:
                                part.unlink(missing_ok=True)
                                raise RuntimeError(f"Checksum mismatch for {Path(spec['rel']).name}")

                            part.replace(dest)
                            logger.info(f"Downloaded and verified {spec['rel']}")

                if pack == "ollama":
                    await self._pull_ollama_model("qwen3.5:4b", on_update=on_update)

                self.state.update({"downloading": False, "current_file": "", "pct": 100})
            except Exception as exc:
                logger.error(f"Model setup failed: {exc}")
                self.state.update({"downloading": False, "error": str(exc)})
            finally:
                if on_update:
                    on_update(self.status())

            return self.status()

    async def _pull_ollama_model(
        self,
        model_name: str,
        on_update: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if subprocess.run(["pgrep", "-x", "ollama"], capture_output=True).returncode != 0:
            subprocess.Popen(["open", "-g", "-a", "Ollama"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            await asyncio.sleep(2.5)

        self.state.update({"current_file": f"Ollama {model_name}", "file_index": 1, "file_count": 1, "pct": 0})
        if on_update:
            on_update(self.status())

        timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=120)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                "http://127.0.0.1:11434/api/pull",
                json={"model": model_name, "stream": True},
            ) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Ollama pull failed with HTTP {resp.status}")
                async for raw_line in resp.content:
                    line = raw_line.decode(errors="replace").strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("error"):
                        raise RuntimeError(str(chunk["error"]))
                    tot = int(chunk.get("total") or 0)
                    comp = int(chunk.get("completed") or 0)
                    if tot > 0:
                        self.state.update({
                            "bytes_done": comp,
                            "bytes_total": tot,
                            "pct": int((comp / tot) * 100),
                        })
                        if on_update:
                            on_update(self.status())

