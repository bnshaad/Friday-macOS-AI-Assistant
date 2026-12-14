"""
Fast deterministic command matcher & compound splitter (Talon-inspired).

Handles ~80% of common voice commands in <1ms without hitting an LLM.
Supports compound commands like:
  "Open Safari and show me the price of the best watch under 35,000"
  -> [open_app("Safari"), smart_search("price of the best watch under 35,000", browser="Safari")]
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any


@dataclasses.dataclass
class FastAction:
    """A single deterministically matched action."""
    action: str
    params: dict[str, Any]


_POLITE_PREFIX = re.compile(
    r"^(?:hey\s+friday|ok\s+friday|friday|hey\s+pilot|ok\s+pilot|pilot|please|can\s+you|could\s+you|would\s+you|just|"
    r"(?:okay|ok|alright|uh+|um+)(?=[,\s]+\S))[,\s]+",
    re.I,
)

# Command verbs allowed to start the second half of a compound split
_COMMAND_START = re.compile(
    r"^(?:open|launch|start|switch\s+to|close|quit|exit|search|google|browse|look\s+up|"
    r"show\s+me|find(?:\s+out)?|get\s+me|check|set|turn|toggle|switch|take|play|pause|resume|"
    r"next|skip|previous|prev|mute|unmute|minimize|maximize|fullscreen|hide|"
    r"snap|move|tile|keep|empty|eject|clean|(?:to\s+)?light\s*mode|(?:to\s+)?dark\s*mode|"
    r"type|dictate|write|create|draft|generate|go\s+to|visit|tell\s+me|what(?:'s|\s+is|\s+are)|"
    r"analyze|read|summarize|explain|solve|answer)\b",
    re.I,
)

_BROWSER_APPS = {"safari", "chrome", "google chrome", "firefox", "arc", "brave", "edge"}
_SEARCH_ENGINES = {"google", "duckduckgo", "ddg", "youtube", "amazon", "flipkart", "github", "perplexity", "wikipedia"}

_TIME_UNITS = {
    "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1,
    "m": 60, "min": 60, "mins": 60, "minute": 60, "minutes": 60,
    "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600,
}


# Phonetic / STT mishearing fixes observed from Parakeet
_PHONETIC_FIXES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\band\s+gravity\b", re.I), "Antigravity"),
    (re.compile(r"\banti\s+gravity\b", re.I), "Antigravity"),
    (re.compile(r"\bchat\s*g[bp]t\b", re.I), "ChatGPT"),
    (re.compile(r"\bkodaks?\b", re.I), "Codex"),
    (re.compile(r"\bconduct\s+physics\b", re.I), "quantum physics"),
    (re.compile(r"\bopen\s+claw\b", re.I), "OpenClaw"),
    (re.compile(r"\bvox\s+pilot\b", re.I), "Friday"),
]


def clean_utterance(text: str) -> str:
    """Normalize STT output (fix common phonetic errors, duplicates, fillers)."""
    cleaned = text.strip().rstrip(".!?,").strip()
    for pat, repl in _PHONETIC_FIXES:
        cleaned = pat.sub(repl, cleaned)
    # Collapse repeated 1-3 word phrases (e.g. "today today", "to the right to the right")
    cleaned = re.sub(r"\b((?:\w+\s+){0,2}\w+)\s+\1\b", r"\1", cleaned, flags=re.I)
    for _ in range(3):
        next_c = _POLITE_PREFIX.sub("", cleaned).lstrip(", ").strip()
        if next_c == cleaned:
            break
        cleaned = next_c
    return cleaned


import difflib
from actions.mac_actions import APP_NAME_ALIASES, _get_installed_apps


def _is_known_app(name: str) -> bool:
    """Return True if `name` matches an installed macOS app or alias."""
    key = name.strip().lower()
    if key.endswith(".app"):
        key = key[:-4]
    elif key.endswith(" app"):
        key = key[:-4].strip()
    if not key:
        return False
    if key in APP_NAME_ALIASES:
        return True
    installed = _get_installed_apps()
    if key in installed:
        return True
    return bool(difflib.get_close_matches(key, installed.keys(), n=1, cutoff=0.72))


def match_single(text: str, active_app: str = "") -> FastAction | None:
    """
    Match a single utterance against deterministic rules (with active-app context).
    Returns FastAction or None if an LLM is needed.
    """
    cmd = clean_utterance(text)
    if not cmd:
        return None
    lower = cmd.lower()
    app_lower = active_app.lower()

    # ── Morning Briefing & Smart Clipboard Routines ───────────────
    if re.match(r"^(?:good\s+morning|morning\s+briefing|daily\s+briefing|start\s+my\s+day|brief\s+me)$", lower):
        return FastAction("morning_briefing", {})

    m = re.match(
        r"^(?:(fix\s+grammar|proofread|clean\s+up|rewrite|polish|format)\s+(?:in\s+|of\s+|my\s+)?clipboard|"
        r"(?:(summarize|explain|translate)\s+(?:what(?:'s|\s+is)\s+in\s+|my\s+)?clipboard(?:\s+(.+))?))$",
        cmd,
        re.I,
    )
    if m:
        is_rewrite = bool(m.group(1))
        return FastAction("smart_clipboard", {"instruction": cmd, "rewrite": is_rewrite})

    # ── Screen-Aware & Webpage-Aware Q&A ──────────────────────────
    if (
        re.match(
            r"^(?:what(?:'s|\s+is)\s+(?:on\s+(?:my\s+|the\s+)?screen|in\s+front\s+of\s+me|visible|displayed|wrong\s+here)(?:\s+right\s+now)?|"
            r"what\s+(?:are\s+you|am\s+i)\s+seeing(?:\s+right\s+now)?|"
            r"what\s+(?:do|can)\s+you\s+see(?:\s+right\s+now|\s+on\s+(?:my\s+|the\s+)?screen)?|"
            r"can\s+you\s+see\s+(?:my\s+|the\s+)?screen|"
            r"what\s+am\s+i\s+looking\s+at(?:\s+right\s+now)?|"
            r"what(?:'s|\s+is)\s+this\s+window\s+showing(?:\s+right\s+now)?|"
            r"(?:explain|summarize)\s+this(?:\s+(?:error|code|selection|selected\s+text|window))?|"
            r"(?:help\s+(?:me\s+)?)?fix\s+this(?:\s+(?:error|code|selection|bug))?|"
            r"(?:explain|summarize|read|use)\s+(?:the\s+|my\s+)?selected\s+text|"
            r"(?:see|look\s+at|check|inspect|analyze|explain|read|describe)\s+(?:what(?:'s|\s+is)\s+on\s+)?(?:my\s+|the\s+)?screen(?:\s+right\s+now)?|"
            r"what\s+is\s+this\s+error(?:\s+on\s+(?:my\s+)?screen)?|"
            r"explain\s+this\s+error)$",
            lower,
        )
    ):
        if app_lower == "preview" and re.match(r"^(?:explain|summarize)\s+this$", lower):
            return FastAction("study_file", {"file_query": "current pdf", "prompt": cmd, "save_to_notes": False})
        return FastAction("ask_screen", {"prompt": cmd})
    if re.match(
        r"^(?:summarize|explain|read|analyze)\s+(?:this\s+|the\s+)?(?:webpage|web\s+page|page|article|tab|site)$",
        lower,
    ):
        return FastAction("summarize_webpage", {"prompt": cmd})

    # ── Window Tiling & Split Layouts ─────────────────────────────
    m = re.match(
        r"^(?:snap|put|move|tile)\s+(.+?)\s+(?:on|to)\s+(?:the\s+)?left\s+and\s+(.+?)\s+(?:on|to)\s+(?:the\s+)?right$",
        cmd, re.I,
    )
    if m:
        return FastAction("split_windows", {"left_app": m.group(1).strip(), "right_app": m.group(2).strip()})
    m = re.match(
        r"^(?:snap|put|move|tile)\s+(.+?)\s+(?:on|to)\s+(?:the\s+)?right\s+and\s+(.+?)\s+(?:on|to)\s+(?:the\s+)?left$",
        cmd, re.I,
    )
    if m:
        return FastAction("split_windows", {"left_app": m.group(2).strip(), "right_app": m.group(1).strip()})
    m = re.match(r"^(?:snap|move|tile)\s+(?:window\s+)?(left|right|top|bottom|center|full)$", lower)
    if m:
        return FastAction("snap_window", {"position": m.group(1)})
    m = re.match(
        r"^(?:open\s+(?:a\s+)?)?split\s*(?:screen)?(?:\s+window)?(?:\s+with)?\s+"
        r"(.+?)\s+(?:on\s+(?:one|the\s+left)\s+side\s+)?and\s+(.+?)"
        r"(?:\s+on\s+(?:the\s+other|the\s+right|one)\s+side)?$",
        cmd, re.I,
    )
    if m:
        return FastAction("split_windows", {"left_app": m.group(1).strip(), "right_app": m.group(2).strip()})

    # ── Hardware & Mac Utilities ──────────────────────────────────
    m = re.match(r"^keep\s+(?:mac\s+|screen\s+)?awake(?:\s+for\s+(\d+)\s*(minutes?|mins?|hours?|hrs?))?$", lower)
    if m:
        val = int(m.group(1)) if m.group(1) else 60
        unit = m.group(2) or "minutes"
        mins = val * 60 if unit.startswith("h") else val
        return FastAction("keep_awake", {"minutes": mins})
    if re.match(r"^(?:stop\s+keep\s+awake|allow\s+sleep)$", lower):
        return FastAction("keep_awake", {"stop": True})
    m = re.match(r"^(?:turn\s+(on|off)\s+wi-?fi|wi-?fi\s+(on|off)|toggle\s+wi-?fi)$", lower)
    if m:
        state = m.group(1) or m.group(2) or "toggle"
        return FastAction("toggle_wifi", {"state": state})
    if re.match(r"^lock(?:\s+(?:the\s+)?screen)?$", lower):
        return FastAction("lock_screen", {})
    if re.match(r"^(?:sleep\s+(?:the\s+)?display|turn\s+off\s+display)$", lower):
        return FastAction("sleep_display", {})
    if re.match(r"^empty(?:\s+(?:the\s+)?)?trash$", lower):
        return FastAction("empty_trash", {})
    if re.match(r"^eject(?:\s+all)?(?:\s+(?:external\s+)?drives?)?$", lower):
        return FastAction("eject_drives", {})
    if re.match(r"^clean\s*up(?:\s+desktop)?\s+screenshots?$", lower):
        return FastAction("cleanup_screenshots", {})
    m = re.match(r"^(?:open|show)\s+(?:my\s+)?(downloads|desktop|documents|applications)(?:\s+folder)?$", lower)
    if m:
        return FastAction("open_folder", {"folder": m.group(1)})

    # ── Active-App Context Shortcuts (Talon-style) ────────────────
    if lower in ("new tab", "open new tab") and any(b in app_lower for b in ("safari", "chrome", "arc", "firefox", "brave")):
        return FastAction("window_control", {"command": "new_tab"})
    if lower in ("close tab", "close this tab") and any(b in app_lower for b in ("safari", "chrome", "arc", "firefox", "brave")):
        return FastAction("window_control", {"command": "close_window"})
    if lower in ("refresh", "reload", "reload page", "refresh page") and any(b in app_lower for b in ("safari", "chrome", "arc", "firefox", "brave")):
        return FastAction("window_control", {"command": "reload"})
    if lower in ("save", "save file"):
        return FastAction("window_control", {"command": "save_document"})

    # ── Persistent Memory (remember / forget) ─────────────────────
    m = re.match(r"^remember\s+(?:that\s+)?(?:my\s+)?(.+?)\s+(?:is|are)\s+(.+)$", cmd, re.I)
    if m:
        return FastAction("remember", {"key": m.group(1).strip(), "value": m.group(2).strip()})
    m = re.match(r"^forget\s+(?:my\s+)?(.+)$", cmd, re.I)
    if m:
        return FastAction("forget", {"key": m.group(1).strip()})

    # ── Accessibility UI Control (AXUIElement) ────────────────────
    if re.match(r"^(?:inspect\s+ui|what(?:'s|\s+is)\s+on\s+(?:the\s+)?screen|list\s+buttons)$", lower):
        return FastAction("ui_inspect", {"max_elements": 25})
    m = re.match(r"^(?:click|press|tap)\s+(?:on\s+)?(?:the\s+)?(.+?)(?:\s+button)?$", cmd, re.I)
    if m:
        return FastAction("ui_click", {"target": m.group(1).strip()})
    m = re.match(r"^fill\s+(?:the\s+)?(.+?)\s+(?:with|as)\s+(.+)$", cmd, re.I)
    if m:
        return FastAction("ui_fill", {"field": m.group(1).strip(), "text": m.group(2).strip()})

    # ── PDF / Open Document / Student File Q&A (Preview / Finder / Spotlight) ──
    m = re.match(
        r"^(?:turn|convert|save)\s+(.+?)\s+(?:into|to)\s+(?:a\s+)?notes?(?:\s+app)?$",
        cmd, re.I,
    )
    if m:
        q_raw = re.sub(r"\b(?:this|the|my|current|open|opened|i opened|pdf|file|document)\b", " ", m.group(1), flags=re.I)
        q_clean = re.sub(r"\s+", " ", q_raw).strip() or "current pdf"
        return FastAction("study_file", {
            "file_query": q_clean,
            "prompt": "Create well-structured study notes with key concepts and bullet points (plain text, no markdown).",
            "save_to_notes": True,
        })

    if (
        (
            re.search(r"\b(?:this|the|my|open|opened|current)\s+(?:pdf|document)\b", lower)
            and not re.match(r"^(?:close|quit|exit|delete|remove|move|rename|copy|open|save\s+as)\b", lower)
        )
        or re.search(r"\bpdf\s+(?:i\s+opened|open)\b", lower)
        or re.match(r"^(?:on\s+)?(?:this|the)\s+pdf\b", lower)
        or (
            app_lower == "preview"
            and (
                re.match(
                    r"^(?:summarize|explain|analyze|read|solve|answer|quiz\s+me\s+on|study|what(?:'s|\s+is)\s+this(?:\s+about)?|what\s+does\s+this\s+say|tell\s+me\s+about\s+this)\b",
                    lower,
                )
                or (
                    re.match(r"^(?:what|how|why|which|where|when|who|can\s+you|answer)\b", lower)
                    and re.search(r"\b(?:this|page|chapter|module|section|topic|question|summary|pdf|document|formula|example)\b", lower)
                )
            )
        )
    ):
        return FastAction("study_file", {"file_query": "current pdf", "prompt": cmd, "save_to_notes": False})

    m = re.match(
        r"^(?:summarize|explain|analyze|read|solve|quiz\s+me\s+on|study|review)\s+(?:the\s+|my\s+)?(.+?)(?:\s+file|\s+pdf)?$",
        cmd, re.I,
    )
    if m and (
        "screenshot" in lower
        or ".pdf" in lower
        or ".txt" in lower
        or ".md" in lower
        or "file" in lower
        or "pdf" in lower
        or "document" in lower
        or "lecture" in lower
        or "chapter" in lower
        or "notes" in lower
    ):
        verb = cmd.split()[0].lower()
        prompt_map = {
            "quiz": "Create 5 concise quiz questions with answers based on this file.",
            "solve": "Solve the problem shown in this file step by step in clear spoken sentences.",
            "explain": "Explain the contents of this file clearly in simple terms.",
            "summarize": "Summarize the key points of this file clearly for studying.",
            "analyze": "Analyze and summarize the key points of this file clearly.",
            "read": "Read and summarize the main points of this file clearly.",
            "study": "Summarize the key concepts and 3 practice questions from this file.",
            "review": "Summarize the main concepts and takeaways from this file.",
        }
        q_raw = re.sub(
            r"\b(?:the|my|this|that|current|open|opened|i opened|pdf|file|document|from|about|on)\b",
            " ",
            m.group(1),
            flags=re.I,
        )
        q_clean = re.sub(r"\s+", " ", q_raw).strip() or "current pdf"
        return FastAction("study_file", {
            "file_query": q_clean,
            "prompt": cmd if len(cmd.split()) > 5 else prompt_map.get(verb, prompt_map["summarize"]),
            "save_to_notes": False,
        })

    # ── Apple Apps (Notes, Reminders, Calendar, Mail) ─────────────
    m = re.match(
        r"^(?:write|create|draft|generate)\s+(?:a\s+note\s+)?(?:about|on)\s+(.+?)"
        r"(?:\s+in\s+(?:it|notes(?:\s+app)?))?"
        r"(?:\s+in\s+(?:almost\s+|about\s+)?(\d+)\s+words?)?$",
        cmd, re.I,
    )
    if m:
        topic = m.group(1).strip()
        words = int(m.group(2)) if m.group(2) else 250
        return FastAction("smart_note", {"topic": topic, "words": words})
    m = re.match(r"^(?:add\s+note|take\s+(?:a\s+)?note|note\s+that)\s+(.+)$", cmd, re.I)
    if m:
        return FastAction("add_note", {"title": "Voice Note", "body": m.group(1).strip()})
    m = re.match(r"^(?:remind\s+me\s+(?:to\s+)?|add\s+(?:a\s+)?reminder\s+(?:to\s+)?)(.+)$", cmd, re.I)
    if m:
        return FastAction("add_reminder", {"title": m.group(1).strip()})
    m = re.match(r"^(?:what(?:'s|\s+is)\s+on\s+my\s+calendar|check\s+(?:my\s+)?calendar)(?:\s+(today|tomorrow))?$", lower)
    if m:
        return FastAction("get_calendar", {"when": m.group(1) or "today"})
    if re.match(r"^(?:read|check|show)\s+(?:my\s+)?(?:unread\s+|latest\s+)?(?:gmail|emails?|mail|inbox)$", lower):
        return FastAction("read_mail", {"limit": 5})
    m = re.match(r"^(?:search|check|find|read)\s+(?:my\s+)?(?:gmail|emails?|mail)\s+from\s+(.+)$", cmd, re.I)
    if m:
        return FastAction("read_mail", {"sender": m.group(1).strip(), "limit": 5})
    m = re.match(r"^(?:search|check|find)\s+(?:my\s+)?(?:gmail|emails?|mail)\s+(?:for|about)\s+(.+)$", cmd, re.I)
    if m:
        return FastAction("read_mail", {"query": m.group(1).strip(), "limit": 5})

    # ── Explicit dictation / typing ───────────────────────────────
    m = re.match(r"^(?:type|dictate)\s+(.+)$", cmd, re.I)
    if m:
        return FastAction("type_text", {"text": m.group(1).strip()})

    # ── URL navigation ────────────────────────────────────────────
    m = re.match(
        r"^(?:open|go\s+to|visit)\s+((?:https?://)?[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/\S*)?)$",
        cmd, re.I,
    )
    if m:
        return FastAction("open_url", {"url": m.group(1).strip()})

    # ── Site-specific search: "search youtube for lofi" ───────────
    m = re.match(r"^search\s+(\w+)\s+for\s+(.+)$", cmd, re.I)
    if m and m.group(1).lower() in _SEARCH_ENGINES:
        return FastAction("web_search", {"engine": m.group(1).lower(), "query": m.group(2).strip()})

    # ── General web search ────────────────────────────────────────
    m = re.match(
        r"^(?:search(?:\s+the\s+web)?(?:\s+for)?|google|look\s+up|find\s+online|browse(?:\s+the)?(?:\s+web)?(?:\s+for)?)\s+(.+)$",
        cmd, re.I,
    )
    if m:
        return FastAction("web_search", {"query": m.group(1).strip()})

    # ── Smart search ("show me the price of...", "check which/what...") ─
    m = re.match(
        r"^(?:show\s+me|find\s+out|find\s+(?:the\s+)?(?:best|top|cheapest|latest|price)|"
        r"check\s+(?:which|what|who|where|when|how)|tell\s+me\s+(?:which|what|who|where|when|how)|"
        r"what\s+is\s+the\s+price\s+of|prices?\s+of)\s+(.+)$",
        cmd, re.I,
    )
    if m:
        keep_full = lower.startswith(("find ", "what ", "prices", "check ", "tell "))
        query = cmd if keep_full else m.group(1).strip()
        if lower.startswith("find out "):
            query = m.group(1).strip()
        elif lower.startswith(("check ", "tell me ")):
            query = re.sub(r"^(?:check|tell\s+me)\s+", "", cmd, flags=re.I).strip()
        query = re.sub(r"^(?:the\s+)", "", query, flags=re.I)
        return FastAction("smart_search", {"query": query})

    # ── File search ───────────────────────────────────────────────
    m = re.match(r"^find\s+files?\s+(?:named\s+|called\s+|matching\s+)?(.+)$", cmd, re.I)
    if m:
        return FastAction("file_search", {"query": m.group(1).strip()})

    # ── App open / close ──────────────────────────────────────────
    m = re.match(r"^(?:open|launch|start|switch\s+to)\s+(.+)$", cmd, re.I)
    if m:
        target = m.group(1).strip()
        if _is_known_app(target):
            return FastAction("open_app", {"app_name": target})

    m = re.match(r"^(?:close|quit|exit)\s+(.+)$", cmd, re.I)
    if m:
        target = m.group(1).strip()
        if _is_known_app(target):
            return FastAction("close_app", {"app_name": target})

    # ── Volume ────────────────────────────────────────────────────
    if re.match(r"^mute(?:\s+(?:the\s+)?(?:volume|sound|audio))?$", lower):
        return FastAction("set_volume", {"level": "mute"})
    if re.match(r"^unmute(?:\s+(?:the\s+)?(?:volume|sound|audio))?$", lower):
        return FastAction("set_volume", {"level": "unmute"})
    if re.match(r"^(?:(?:turn\s+)?volume\s+up|louder|increase\s+(?:the\s+)?volume)$", lower):
        return FastAction("set_volume", {"level": "+15"})
    if re.match(r"^(?:(?:turn\s+)?volume\s+down|quieter|lower\s+(?:the\s+)?volume|decrease\s+(?:the\s+)?volume)$", lower):
        return FastAction("set_volume", {"level": "-15"})
    m = re.match(r"^(?:set\s+)?(?:the\s+)?volume\s+(?:to\s+)?(\d+)(?:\s*(?:percent|%))?$", lower)
    if m:
        return FastAction("set_volume", {"level": int(m.group(1))})

    # ── Dark / Light mode ─────────────────────────────────────────
    if re.match(r"^(?:toggle\s+|switch\s+(?:to\s+)?|turn\s+on\s+|enable\s+|to\s+)?(?:dark\s*mode|night\s*mode)$", lower):
        return FastAction("toggle_dark_mode", {"mode": "toggle" if lower.startswith("toggle") else "dark"})
    if re.match(r"^(?:turn\s+on\s+|enable\s+|switch\s+to\s+|to\s+)?light\s*mode$", lower):
        return FastAction("toggle_dark_mode", {"mode": "light"})

    # ── Screenshot ────────────────────────────────────────────────
    m = re.match(r"^(?:take\s+(?:a\s+)?)?screenshot(?:\s+(?:of\s+)?(selection|window|full))?$", lower)
    if m:
        return FastAction("take_screenshot", {"region": m.group(1) or "full"})

    # ── Music ─────────────────────────────────────────────────────
    if re.match(r"^play(?:\s+music)?$", lower):
        return FastAction("control_music", {"command": "play"})
    if re.match(r"^(?:pause|stop)(?:\s+music)?$", lower):
        return FastAction("control_music", {"command": "pause"})
    if re.match(r"^resume(?:\s+music)?$", lower):
        return FastAction("control_music", {"command": "play"})
    if re.match(r"^(?:next|skip)(?:\s+(?:song|track))?$", lower):
        return FastAction("control_music", {"command": "next"})
    if re.match(r"^(?:previous|prev|back)(?:\s+(?:song|track))?$", lower):
        return FastAction("control_music", {"command": "previous"})

    # ── Timer ─────────────────────────────────────────────────────
    m = re.match(
        r"^(?:set\s+(?:a\s+)?)?timer\s+(?:for\s+)?(\d+)\s*"
        r"(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)(?:\s+(?:called|for|named)\s+(.+))?$",
        lower,
    )
    if m:
        val = int(m.group(1))
        unit = _TIME_UNITS.get(m.group(2), 60)
        label = m.group(3).strip() if m.group(3) else "Timer"
        return FastAction("timer_alarm", {"seconds": val * unit, "label": label})

    # ── System info ───────────────────────────────────────────────
    if re.match(r"^(?:what(?:'s|\s+is)\s+(?:the\s+)?time|what\s+time\s+is\s+it|current\s+time)$", lower):
        return FastAction("system_info", {"topic": "time"})
    if re.match(r"^(?:what(?:'s|\s+is)\s+(?:the\s+|today's\s+)?date|what\s+day\s+is\s+it)$", lower):
        return FastAction("system_info", {"topic": "date"})
    if re.match(r"^(?:check\s+|what(?:'s|\s+is)\s+(?:my\s+|the\s+)?)?battery(?:\s+(?:level|status|percentage))?$", lower):
        return FastAction("system_info", {"topic": "battery"})
    if re.match(r"^(?:check\s+)?(?:disk\s+space|storage(?:\s+(?:left|free))?)$", lower):
        return FastAction("system_info", {"topic": "disk"})
    if re.match(r"^(?:check\s+)?wi-?fi(?:\s+name)?$", lower):
        return FastAction("system_info", {"topic": "wifi"})

    # ── Clipboard ─────────────────────────────────────────────────
    if re.match(r"^(?:read|what(?:'s|\s+is)\s+(?:on|in)\s+(?:the\s+)?)(?:clipboard)$", lower):
        return FastAction("clipboard_ops", {"operation": "read"})

    # ── Window control ────────────────────────────────────────────
    if re.match(r"^minimize(?:\s+(?:the\s+)?window)?$", lower):
        return FastAction("window_control", {"command": "minimize"})
    if re.match(r"^maximize(?:\s+(?:the\s+)?window)?$", lower):
        return FastAction("window_control", {"command": "maximize"})
    if re.match(r"^(?:toggle\s+)?full\s*screen$", lower):
        return FastAction("window_control", {"command": "fullscreen"})
    if re.match(r"^hide(?:\s+(?:this\s+)?(?:window|app))?$", lower):
        return FastAction("window_control", {"command": "hide"})

    return None


def match_compound(text: str, active_app: str = "") -> list[FastAction] | None:
    """
    Attempt to match single or compound voice commands deterministically.
    Returns a list of FastAction if ALL parts matched, else None (fall back to AI).
    """
    cleaned = clean_utterance(text)

    # Implicit browser query without connector: "Open Safari GTA 6 News", "Open Chrome best watches"
    m_browser = re.match(
        r"^(?:open|launch|start)\s+(google\s+chrome|safari|chrome|firefox|arc|brave|edge|youtube)\s+(.+)$",
        cleaned,
        re.I,
    )
    if m_browser:
        target = m_browser.group(1).strip()
        rest = m_browser.group(2).strip()
        # Only rewrite as search if the remainder isn't a connector or generic app suffix
        if (
            rest
            and not re.match(r"^(?:and|then|also)\b", rest, re.I)
            and rest.lower() not in ("app", "application", "browser", "window", "tab")
        ):
            if target.lower() == "youtube":
                return [FastAction("web_search", {"engine": "youtube", "query": rest})]
            return [
                FastAction("open_app", {"app_name": target}),
                FastAction("web_search", {"query": rest, "browser": target}),
            ]

    # Single match first
    single = match_single(text, active_app=active_app)
    if single:
        return [single]

    # Split on connectors only when followed by a command verb
    parts = re.split(r"\s+(?:and\s+then|then|and\s+also|also|and)\s+", text.strip(), flags=re.I)
    if len(parts) < 2:
        return None

    # Re-join parts whose right side is NOT a command (e.g. "mac and cheese")
    merged: list[str] = [parts[0]]
    for part in parts[1:]:
        cleaned_part = clean_utterance(part)
        if _COMMAND_START.match(cleaned_part):
            merged.append(part)
        else:
            merged[-1] = f"{merged[-1]} and {part}"

    if len(merged) < 2:
        return None

    actions: list[FastAction] = []
    active_browser = ""

    for segment in merged:
        act = match_single(segment, active_app=active_app)
        if not act:
            return None  # Let AI handle if any part isn't recognized

        # Propagate opened browser into subsequent web_search / smart_search / open_url
        if act.action == "open_app":
            app_lower = str(act.params.get("app_name", "")).lower()
            if app_lower in _BROWSER_APPS:
                active_browser = str(act.params["app_name"])
        elif act.action in ("web_search", "smart_search", "open_url") and active_browser:
            act.params.setdefault("browser", active_browser)

        actions.append(act)

    return actions

