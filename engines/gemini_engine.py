"""Gemini API engine adapter with strict timeout, HTTP pooling, and SSE streaming."""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any, AsyncIterator

import aiohttp

from .base import AIResponse, BaseEngine, ToolCall, build_action_prompt
from .privacy import PrivacyPolicy, strip_sensitive_context_for_cloud


class GeminiEngine(BaseEngine):
    name = "gemini"

    def __init__(self, config: dict[str, Any], privacy: PrivacyPolicy | None = None) -> None:
        super().__init__(config)
        self.model = config.get("model", "gemini-3.8-flash")
        raw_key = config.get("api_key", "")
        if raw_key.startswith("${") and raw_key.endswith("}"):
            env_name = raw_key[2:-1]
            self.api_key = os.environ.get(env_name, "")
        else:
            self.api_key = raw_key
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"
        self.timeout_seconds = float(config.get("timeout_seconds", 8.0))
        self.attachment_timeout_seconds = float(config.get("attachment_timeout_seconds", 18.0))
        self.privacy = privacy or PrivacyPolicy()
        self._session: aiohttp.ClientSession | None = None

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    def _build_payload(
        self,
        prompt: str,
        conversation: list[dict[str, str]] | None = None,
        include_actions: bool = True,
        use_search_grounding: bool = False,
        attachments: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        contents = []
        if conversation:
            for msg in conversation:
                role = "user" if msg["role"] == "user" else "model"
                contents.append({
                    "role": role,
                    "parts": [{"text": msg["content"]}],
                })
        user_parts: list[dict[str, Any]] = []
        if attachments:
            for att in attachments:
                if "text" in att:
                    user_parts.append({"text": att["text"]})
                elif "data" in att and "mime_type" in att:
                    user_parts.append({
                        "inlineData": {
                            "mimeType": att["mime_type"],
                            "data": att["data"],
                        }
                    })
        user_parts.append({"text": prompt})
        contents.append({
            "role": "user",
            "parts": user_parts,
        })

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }

        sys_text = self.system_prompt or ""
        if include_actions:
            sys_text += build_action_prompt(prompt)
        if sys_text:
            payload["systemInstruction"] = {"parts": [{"text": sys_text}]}

        if use_search_grounding:
            payload["tools"] = [{"google_search": {}}]

        return payload

    async def generate(
        self,
        prompt: str,
        conversation: list[dict[str, str]] | None = None,
        tools: list[dict] | None = None,
        include_actions: bool = True,
        use_search_grounding: bool = False,
        attachments: list[dict[str, str]] | None = None,
    ) -> AIResponse:
        if self.privacy.local_only:
            return AIResponse(
                text="Cloud AI disabled in Local-Only Mode.",
                engine_name=self.name,
                model="gemini-blocked-error",
                latency_ms=0.0,
            )
        if not self.api_key:
            return AIResponse(
                text="Gemini API key not configured.",
                engine_name=self.name,
                model="gemini-error",
                latency_ms=0.0,
            )
        safe_prompt = strip_sensitive_context_for_cloud(prompt)
        payload = self._build_payload(
            safe_prompt,
            conversation=conversation,
            include_actions=include_actions,
            use_search_grounding=use_search_grounding,
            attachments=attachments,
        )
        url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"
        total_timeout = self.attachment_timeout_seconds if attachments else self.timeout_seconds
        timeout = aiohttp.ClientTimeout(total=total_timeout, connect=3.0)

        t0 = time.monotonic()
        try:
            session = self._get_session()
            async with session.post(url, json=payload, timeout=timeout) as resp:
                data = await resp.json()
        except asyncio.TimeoutError:
            return AIResponse(
                text=f"Gemini timed out after {total_timeout:.0f}s.",
                engine_name=self.name,
                model="gemini-error",
                latency_ms=(time.monotonic() - t0) * 1000,
            )
        except Exception as exc:
            return AIResponse(
                text=f"Gemini error: {exc}",
                engine_name=self.name,
                model="gemini-error",
                latency_ms=(time.monotonic() - t0) * 1000,
            )

        latency = (time.monotonic() - t0) * 1000
        text = ""
        tool_calls: list[ToolCall] = []
        used_model = self.model
        try:
            candidate = data["candidates"][0]
            parts = candidate["content"]["parts"]
            for part in parts:
                if "text" in part:
                    text += part["text"]
                elif "functionCall" in part:
                    fc = part["functionCall"]
                    tool_calls.append(
                        ToolCall(name=fc["name"], arguments=fc.get("args", {}))
                    )
        except (KeyError, IndexError):
            text = str(data.get("error", {}).get("message", "Gemini error"))
            used_model = "gemini-error"

        if not tool_calls and used_model != "gemini-error":
            tool_calls = self._parse_tool_calls(text)

        return AIResponse(
            text=text,
            tool_calls=tool_calls,
            engine_name=self.name,
            model=used_model,
            latency_ms=latency,
            raw=data,
        )

    async def generate_stream(
        self,
        prompt: str,
        conversation: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        """Stream spoken plain-text chunks from Gemini SSE endpoint."""
        if self.privacy.local_only:
            raise RuntimeError("Cloud AI disabled in Local-Only Mode.")
        if not self.api_key:
            raise RuntimeError("Gemini API key not configured.")
        safe_prompt = strip_sensitive_context_for_cloud(prompt)
        payload = self._build_payload(
            safe_prompt,
            conversation=conversation,
            include_actions=False,
        )
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent?alt=sse&key={self.api_key}"
        timeout = aiohttp.ClientTimeout(total=self.timeout_seconds + 6.0, sock_read=self.timeout_seconds, connect=3.0)
        session = self._get_session()

        async with session.post(url, json=payload, timeout=timeout) as resp:
            if resp.status != 200:
                err = await resp.text()
                raise RuntimeError(err[:200] or f"Gemini HTTP {resp.status}")
            async for raw_line in resp.content:
                line = raw_line.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                json_str = line[5:].strip()
                if not json_str or json_str == "[DONE]":
                    continue
                try:
                    data = json.loads(json_str)
                    parts = data["candidates"][0]["content"]["parts"]
                    for part in parts:
                        txt = part.get("text", "")
                        if txt:
                            yield txt
                except Exception:
                    continue

    async def health_check(self) -> bool:
        if self.privacy.local_only or not self.api_key:
            return False
        url = f"{self.base_url}/models?key={self.api_key}"
        try:
            session = self._get_session()
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=4.0)) as resp:
                return resp.status == 200
        except Exception:
            return False
