"""OpenClaw engine adapter — delegates complex multi-step automation."""

from __future__ import annotations

import asyncio
import subprocess
import time
from typing import Any

import aiohttp

from .base import AIResponse, BaseEngine, ToolCall


class OpenClawEngine(BaseEngine):
    name = "openclaw"

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.gateway_url = config.get("gateway_url", "http://localhost:3100")

    async def generate(
        self,
        prompt: str,
        conversation: list[dict[str, str]] | None = None,
        tools: list[dict] | None = None,
    ) -> AIResponse:
        """
        Send a task to OpenClaw via `openclaw agent` CLI (uses running Gateway).
        """
        t0 = time.monotonic()

        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                "openclaw", "agent",
                "--session-id", "friday",
                "--message", prompt,
                "--timeout", "8",
                "--json",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=10)
            raw_out = stdout_b.decode(errors="replace").strip() or stderr_b.decode(errors="replace").strip()
            latency = (time.monotonic() - t0) * 1000

            if proc.returncode != 0:
                return AIResponse(
                    text=f"OpenClaw error: {raw_out or f'exit code {proc.returncode}'}",
                    engine_name=self.name,
                    model="openclaw-error",
                    latency_ms=latency,
                )

            text = raw_out
            try:
                import json as _json
                parsed = _json.loads(raw_out)
                if isinstance(parsed, dict):
                    if parsed.get("ok") is False and "error" in parsed:
                        return AIResponse(
                            text=f"OpenClaw error: {parsed['error'].get('message', raw_out)}",
                            engine_name=self.name,
                            model="openclaw-error",
                            latency_ms=latency,
                        )
                    text = (
                        parsed.get("reply")
                        or parsed.get("response")
                        or parsed.get("text")
                        or parsed.get("content")
                        or (parsed.get("result", {}) or {}).get("text")
                        or raw_out
                    )
            except Exception:
                pass

            tool_calls = self._parse_tool_calls(str(text))

            return AIResponse(
                text=str(text),
                tool_calls=tool_calls,
                engine_name=self.name,
                model="openclaw-cli",
                latency_ms=latency,
            )
        except asyncio.CancelledError:
            if proc and proc.returncode is None:
                try:
                    proc.kill()
                    await proc.wait()
                except ProcessLookupError:
                    pass
            raise
        except asyncio.TimeoutError:
            if proc and proc.returncode is None:
                proc.kill()
                await proc.wait()
            latency = (time.monotonic() - t0) * 1000
            return AIResponse(
                text="OpenClaw timed out after 10 seconds.",
                engine_name=self.name,
                model="openclaw-error",
                latency_ms=latency,
            )
        except Exception as exc:
            latency = (time.monotonic() - t0) * 1000
            return AIResponse(
                text=f"OpenClaw unavailable: {exc or type(exc).__name__}",
                engine_name=self.name,
                model="openclaw-error",
                latency_ms=latency,
            )

    async def health_check(self) -> bool:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{self.gateway_url}/api/health",
                    timeout=aiohttp.ClientTimeout(total=5),
                ) as resp:
                    return resp.status == 200
        except Exception:
            # Check CLI availability
            try:
                result = subprocess.run(
                    ["openclaw", "--version"],
                    capture_output=True,
                    timeout=5,
                )
                return result.returncode == 0
            except Exception:
                return False

