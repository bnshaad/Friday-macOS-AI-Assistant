"""Base class, canonical action definitions, and response types for AI engines."""

from __future__ import annotations

import abc
import dataclasses
import json
import re
from typing import Any


VALID_ACTIONS = [
    "open_app",
    "close_app",
    "open_url",
    "web_search",
    "run_shell",
    "set_volume",
    "toggle_dark_mode",
    "take_screenshot",
    "control_music",
    "file_search",
    "clipboard_ops",
    "type_text",
    "window_control",
    "system_info",
    "notification",
    "timer_alarm",
    "ui_inspect",
    "ui_click",
    "ui_fill",
    "add_note",
    "add_reminder",
    "get_calendar",
    "read_mail",
    "draft_mail",
    "remember",
    "forget",
    "snap_window",
    "split_windows",
    "keep_awake",
    "toggle_wifi",
    "lock_screen",
    "sleep_display",
    "empty_trash",
    "eject_drives",
    "cleanup_screenshots",
    "open_folder",
    "study_file",
    "ask_screen",
    "summarize_webpage",
    "morning_briefing",
    "smart_clipboard",
    "smart_search",
]

ACTION_ALIASES = {
    "open": "open_app",
    "launch": "open_app",
    "start": "open_app",
    "close": "close_app",
    "quit": "close_app",
    "exit": "close_app",
    "search": "web_search",
    "google": "web_search",
    "google_search": "web_search",
    "search_web": "web_search",
    "browse": "open_url",
    "open_browser": "open_url",
    "volume": "set_volume",
    "set_vol": "set_volume",
    "dark_mode": "toggle_dark_mode",
    "darkmode": "toggle_dark_mode",
    "screenshot": "take_screenshot",
    "screen_capture": "take_screenshot",
    "music": "control_music",
    "play_music": "control_music",
    "search_file": "file_search",
    "find_file": "file_search",
    "clipboard": "clipboard_ops",
    "type": "type_text",
    "dictate": "type_text",
    "window": "window_control",
    "info": "system_info",
    "notify": "notification",
    "timer": "timer_alarm",
    "alarm": "timer_alarm",
    "shell": "run_shell",
    "bash": "run_shell",
    "terminal": "run_shell",
    "click": "ui_click",
    "press": "ui_click",
    "inspect": "ui_inspect",
    "fill": "ui_fill",
    "note": "add_note",
    "reminder": "add_reminder",
    "calendar": "get_calendar",
    "mail": "read_mail",
    "gmail": "read_mail",
    "search_mail": "read_mail",
    "email": "draft_mail",
}

_CORE_ACTION_PROMPT = """
Output ONLY valid JSON: {"steps": [{"action": "NAME", "params": {...}}], "reply": "short spoken text"}
Actions: open_app(app_name), close_app(app_name), smart_search(query, browser), web_search(query, engine, browser), open_url(url, browser), set_volume(level), toggle_dark_mode(mode), snap_window(position), split_windows(left_app, right_app), window_control(command), control_music(command), take_screenshot(region), system_info(topic), timer_alarm(seconds, label), toggle_wifi(state), add_note(title, body), add_reminder(title).
Values: level=0-100|"+15"|"mute"; mode="dark"|"light"|"toggle"; position="left"|"right"|"top"|"bottom"|"center"|"full"; state="on"|"off"|"toggle".
Rules: Prefer structured Mac actions only (never invent shell commands). Use smart_search when user asks a question to search and answer; use steps=[] and brief spoken text for direct Q&A.
"""

# Conditionally appended at the tail ONLY when matching keywords appear (preserves static KV prefix)
_EXTENDED_ACTION_GROUPS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b(click|press|tap|buttons?|inspect|ui|fill|fields?|type|dictate|clipboard|paste|copy|grammar|proofread|rewrite)\b", re.I),
        "ui_inspect(max_elements), ui_click(target), ui_fill(field, text), type_text(text), clipboard_ops(operation, text), smart_clipboard(instruction, rewrite)",
    ),
    (
        re.compile(r"\b(mails?|emails?|gmail|inbox|calendar|schedules?|events?|meetings?|morning|briefings?)\b", re.I),
        "get_calendar(when), read_mail(limit, query, sender), draft_mail(to, subject, body, provider), morning_briefing()",
    ),
    (
        re.compile(r"\b(files?|folders?|downloads|desktop|documents|awake|sleep|lock|trash|eject|clean|screenshots?|remember|forget)\b", re.I),
        "file_search(query, path), open_folder(folder), keep_awake(minutes), lock_screen(), sleep_display(), empty_trash(), eject_drives(), cleanup_screenshots(), remember(key, value), forget(key)",
    ),
    (
        re.compile(r"\b(screen|seeing|see|visible|pdf|documents?|files?|notes?|webpage|web\s+page|website|site|articles?|tabs?|browser\s+page|summarize|analyze|read)\b", re.I),
        "study_file(file_query, prompt, save_to_notes), ask_screen(prompt), summarize_webpage(prompt)",
    ),
]

ACTION_INSTRUCTIONS = _CORE_ACTION_PROMPT


def build_action_prompt(user_text: str = "") -> str:
    """Build an intent-filtered compact action prompt with static prefix first."""
    extras = [spec for pat, spec in _EXTENDED_ACTION_GROUPS if user_text and pat.search(user_text)]
    if not extras:
        return _CORE_ACTION_PROMPT
    return _CORE_ACTION_PROMPT + "Extra actions: " + ", ".join(extras) + "\n"


def normalize_action_params(params: dict[str, Any]) -> dict[str, Any]:
    """Normalize common LLM parameter aliases into canonical action param names."""
    out = dict(params)
    if "application" in out and "app_name" not in out:
        out["app_name"] = out.pop("application")
    elif "app" in out and "app_name" not in out and set(out.keys()) <= {"app", "position"}:
        out["app_name"] = out.pop("app")
    if "q" in out and "query" not in out:
        out["query"] = out.pop("q")
    if "direction" in out and "position" not in out:
        out["position"] = out.pop("direction")
    return out


_ERROR_MARKERS = (
    "high demand",
    "exceeded your current quota",
    "rate-limit",
    "try again later",
    "timed out",
    "gemini error",
    "openclaw error",
    "openclaw unavailable",
)


def is_error_response(text: str, model: str = "") -> bool:
    """Return True if an AIResponse represents a transient backend/API failure."""
    if model.endswith("-error"):
        return True
    lower = (text or "").lower()
    return any(marker in lower for marker in _ERROR_MARKERS)


def resolve_action_name(raw_name: str) -> str:
    """Resolve an LLM-emitted action/tool name to a canonical action name."""
    key = raw_name.strip().lower()
    if key in VALID_ACTIONS:
        return key
    if key in ACTION_ALIASES:
        return ACTION_ALIASES[key]
    stripped = key.replace("_app", "").replace("run_", "")
    return ACTION_ALIASES.get(stripped, key)


@dataclasses.dataclass
class ToolCall:
    """Represents a parsed tool/function call from an AI response."""
    name: str
    arguments: dict[str, Any]


@dataclasses.dataclass
class AIResponse:
    """Unified response from any AI engine."""
    text: str
    tool_calls: list[ToolCall] = dataclasses.field(default_factory=list)
    engine_name: str = ""
    model: str = ""
    latency_ms: float = 0.0
    raw: Any = None
    streamed: bool = False

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0


class BaseEngine(abc.ABC):
    """Abstract base for AI engine adapters."""

    name: str = "base"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.system_prompt = config.get("system_prompt", "")
        self.temperature = config.get("temperature", 0.7)
        self.max_tokens = config.get("max_tokens", 1024)

    @abc.abstractmethod
    async def generate(
        self,
        prompt: str,
        conversation: list[dict[str, str]] | None = None,
        tools: list[dict] | None = None,
    ) -> AIResponse:
        """Send a prompt and return a unified AIResponse."""
        ...

    @abc.abstractmethod
    async def health_check(self) -> bool:
        """Return True if the engine is reachable and ready."""
        ...

    async def close(self) -> None:
        """Clean up persistent network sessions if any."""
        return None

    @staticmethod
    def strip_thinking(text: str) -> str:
        """Remove <think>...</think> blocks emitted by reasoning models like Qwen 3.5."""
        return re.sub(r"<think>[\s\S]*?</think>", "", text).strip()

    @staticmethod
    def _coerce_step_to_tool_call(step: dict[str, Any]) -> ToolCall | None:
        """Convert a parsed step dict into a canonical ToolCall, handling omitted params."""
        name = (
            step.get("action")
            or step.get("tool")
            or step.get("name")
            or step.get("function")
        )
        if not name:
            return None
        params = (
            step.get("params")
            or step.get("arguments")
            or step.get("args")
            or step.get("parameters")
            or {}
        )
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError:
                params = {}
        if not isinstance(params, dict) or not params:
            skip_keys = {
                "action", "tool", "name", "function",
                "params", "arguments", "args", "parameters", "reply",
            }
            params = {k: v for k, v in step.items() if k not in skip_keys}
        return ToolCall(
            name=resolve_action_name(str(name)),
            arguments=normalize_action_params(params),
        )

    def _parse_tool_calls(self, text: str) -> list[ToolCall]:
        """Extract JSON tool calls from raw LLM text output."""
        cleaned = self.strip_thinking(text)
        calls: list[ToolCall] = []

        json_blocks = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", cleaned)
        bare_blocks = re.findall(
            r'(\{"action"\s*:[\s\S]*?\}|\{"tool"\s*:[\s\S]*?\}|\{"name"\s*:[\s\S]*?\})',
            cleaned,
        )

        for raw in json_blocks + bare_blocks:
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            tc = self._coerce_step_to_tool_call(obj)
            if tc:
                calls.append(tc)

        seen: set[tuple[str, str]] = set()
        unique: list[ToolCall] = []
        for c in calls:
            key = (c.name, json.dumps(c.arguments, sort_keys=True))
            if key not in seen:
                seen.add(key)
                unique.append(c)

        return unique
