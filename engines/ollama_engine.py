"""Ollama engine adapter — low-latency local inference with pooled HTTP, KV caching, and token streaming."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, AsyncIterator

import aiohttp

from .base import AIResponse, BaseEngine, ToolCall, build_action_prompt

logger = logging.getLogger("friday.ollama")


RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "params": {"type": "object"},
                },
                "required": ["action", "params"],
            },
        },
        "reply": {"type": "string"},
    },
    "required": ["steps", "reply"],
}


class OllamaEngine(BaseEngine):
    name = "qwen_local"

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.base_url = config.get("base_url", "http://localhost:11434").rstrip("/")
        self.model = config.get("model", "qwen3.5:4b")
        self.num_ctx = int(config.get("num_ctx", 2048))
        self.keep_alive = config.get("keep_alive", -1)
        self.timeout_seconds = float(config.get("timeout_seconds", 30.0))
        self._session: aiohttp.ClientSession | None = None

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.timeout_seconds, connect=3.0)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        stream: bool = False,
        structured: bool = False,
        num_predict: int | None = None,
        num_ctx: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_predict": num_predict if num_predict is not None else self.max_tokens,
                "num_ctx": num_ctx if num_ctx is not None else self.num_ctx,
            },
        }
        if structured:
            payload["format"] = RESPONSE_SCHEMA
        return payload

    def _build_messages(
        self,
        prompt: str,
        conversation: list[dict[str, str]] | None = None,
        structured: bool = True,
        images: list[str] | None = None,
        system_override: str | None = None,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if system_override is not None:
            sys_content = system_override
        elif structured:
            sys_content = (self.system_prompt or "") + build_action_prompt(prompt)
        else:
            sys_content = self.system_prompt or ""

        if sys_content:
            messages.append({"role": "system", "content": sys_content})
        if conversation:
            messages.extend(conversation)
        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user_msg["images"] = images
        messages.append(user_msg)
        return messages

    async def generate(
        self,
        prompt: str,
        conversation: list[dict[str, str]] | None = None,
        tools: list[dict] | None = None,
        structured: bool = True,
        images: list[str] | None = None,
        num_ctx: int | None = None,
    ) -> AIResponse:
        messages = self._build_messages(
            prompt, conversation=conversation, structured=structured, images=images
        )
        payload = self._build_payload(
            messages, stream=False, structured=structured, num_ctx=num_ctx
        )

        t0 = time.monotonic()
        try:
            session = self._get_session()
            async with session.post(f"{self.base_url}/api/chat", json=payload) as resp:
                data = await resp.json()
        except Exception as exc:
            latency = (time.monotonic() - t0) * 1000
            return AIResponse(
                text=f"Ollama error: {exc}",
                engine_name=self.name,
                model=f"{self.model}-error",
                latency_ms=latency,
            )

        latency = (time.monotonic() - t0) * 1000
        if isinstance(data, dict) and data.get("error"):
            return AIResponse(
                text=f"Ollama error: {data['error']}",
                engine_name=self.name,
                model=f"{self.model}-error",
                latency_ms=latency,
                raw=data,
            )

        msg = data.get("message", {})
        raw_text = msg.get("content", "")
        text = self.strip_thinking(raw_text)

        tool_calls: list[ToolCall] = []
        if structured:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    for step in parsed.get("steps", []) or []:
                        if isinstance(step, dict):
                            tc = self._coerce_step_to_tool_call(step)
                            if tc:
                                tool_calls.append(tc)
                    text = str(parsed.get("reply", "")).strip()
            except Exception:
                tool_calls = self._parse_tool_calls(text)
        else:
            tool_calls = self._parse_tool_calls(text)

        return AIResponse(
            text=text,
            tool_calls=tool_calls,
            engine_name=self.name,
            model=self.model,
            latency_ms=latency,
            raw=data,
        )

    async def generate_stream(
        self,
        prompt: str,
        conversation: list[dict[str, str]] | None = None,
        system_override: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream plain text tokens directly from Ollama /api/chat (no JSON schema overhead)."""
        messages = self._build_messages(
            prompt,
            conversation=conversation,
            structured=False,
            system_override=system_override,
        )
        payload = self._build_payload(messages, stream=True, structured=False)
        session = self._get_session()

        in_think = False
        carry = ""

        async with session.post(f"{self.base_url}/api/chat", json=payload) as resp:
            async for raw_line in resp.content:
                line = raw_line.decode(errors="replace").strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue

                token = chunk.get("message", {}).get("content", "")
                if token:
                    buf = carry + token
                    carry = ""
                    while buf:
                        if in_think:
                            end_idx = buf.find("</think>")
                            if end_idx == -1:
                                carry = buf[-10:]
                                buf = ""
                            else:
                                buf = buf[end_idx + len("</think>") :]
                                in_think = False
                        else:
                            start_idx = buf.find("<think>")
                            if start_idx == -1:
                                # Keep a short tail if partial "<think" tag could be splitting across chunks
                                partial_idx = buf.rfind("<")
                                if partial_idx != -1 and "<think>".startswith(buf[partial_idx:]):
                                    if partial_idx > 0:
                                        yield buf[:partial_idx]
                                    carry = buf[partial_idx:]
                                else:
                                    yield buf
                                buf = ""
                            else:
                                if start_idx > 0:
                                    yield buf[:start_idx]
                                buf = buf[start_idx + len("<think>") :]
                                in_think = True

                if chunk.get("done"):
                    break

        if carry and not in_think and not "<think>".startswith(carry):
            yield carry

    async def warmup(self) -> None:
        """Pre-load weights and prime KV cache at startup so command #1 is fast."""
        try:
            messages = self._build_messages("hi", structured=True)
            payload = self._build_payload(messages, stream=False, structured=False, num_predict=1)
            session = self._get_session()
            t0 = time.monotonic()
            async with session.post(f"{self.base_url}/api/chat", json=payload) as resp:
                await resp.read()
            logger.info(f"Pre-warmed Ollama {self.model} in {(time.monotonic() - t0)*1000:.0f}ms")
        except Exception as exc:
            logger.debug(f"Ollama warmup skipped: {exc}")

    async def health_check(self) -> bool:
        try:
            session = self._get_session()
            async with session.get(
                f"{self.base_url}/api/tags",
                timeout=aiohttp.ClientTimeout(total=5.0),
            ) as resp:
                return resp.status == 200
        except Exception:
            return False
