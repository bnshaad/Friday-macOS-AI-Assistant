"""
Centralized Privacy Policy & Cloud Transmission Guardrails for Friday.

Enforces:
- Local-first inference whenever practical
- Persistent Local-Only Mode checked at both router and cloud engine boundaries
- Explicit consent required before sending sensitive user context to Cloud AI (Gemini)
- Zero automatic upload of personal memory/preferences to cloud AI
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SENSITIVE_CATEGORIES: dict[str, str] = {
    "screenshot": "your screen screenshot",
    "screen_accessibility": "your visible screen text",
    "pdf_document": "your document content",
    "clipboard": "your clipboard content",
    "email_calendar": "your email or calendar content",
    "notes": "your personal notes",
    "webpage": "the active webpage in your browser",
    "memory": "your stored memory data",
}

_SENSITIVE_TEXT_RE = re.compile(
    r"\b("
    r"screenshots?|screen|what\s+am\s+i\s+seeing|visible|pdfs?|documents?|files?|"
    r"clipboards?|pbpaste|emails?|gmails?|inbox|calendar|schedules?|meetings?|"
    r"notes?|remember|passwords?|secrets?|tokens?|api\s*keys?|credentials?|private"
    r")\b",
    re.I,
)


class CloudConsentRequired(Exception):
    """Raised when a sensitive operation would require sending data to Cloud AI."""

    def __init__(self, category: str, description: str) -> None:
        self.category = category
        self.description = description
        super().__init__(description)


def is_sensitive_text(text: str) -> str | None:
    """Return sensitive category hint if prompt text appears to involve private user data."""
    if not text:
        return None
    m = _SENSITIVE_TEXT_RE.search(text)
    if not m:
        return None
    tok = m.group(1).lower()
    if tok.startswith(("screen", "what", "visible")):
        return "screenshot"
    if tok.startswith(("pdf", "doc", "file")):
        return "pdf_document"
    if tok.startswith(("clip", "pbpaste")):
        return "clipboard"
    if tok.startswith(("email", "gmail", "inbox", "cal", "sched", "meet")):
        return "email_calendar"
    if tok.startswith("note"):
        return "notes"
    return "memory"


def strip_sensitive_context_for_cloud(prompt: str) -> str:
    """Defense-in-depth: strip injected local memory or active-app headers before cloud calls."""
    if not prompt:
        return ""
    cleaned = re.sub(
        r"\n*User memory/preferences:[\s\S]*$",
        "",
        prompt,
        flags=re.I,
    )
    cleaned = re.sub(r"\n*\[Active app:[^\]]*\]", "", cleaned, flags=re.I)
    return cleaned.strip()


@dataclass
class PrivacyPolicy:
    """Centralized privacy state shared across Router, GeminiEngine, and VoxPilot."""

    local_only: bool = False
    require_cloud_consent: bool = True

    def can_use_cloud(
        self,
        *,
        sensitive: bool = False,
        cloud_approved: bool = False,
        category: str = "context",
    ) -> tuple[bool, str]:
        """Determine whether a cloud AI request is permitted under current policy."""
        if self.local_only:
            return False, "Cloud AI is disabled because Local-Only Mode is enabled."
        if sensitive and self.require_cloud_consent and not cloud_approved:
            label = SENSITIVE_CATEGORIES.get(category, "sensitive content")
            return False, f"Permission required before sending {label} to Gemini Cloud AI."
        return True, "allowed"

    @staticmethod
    def provider_kind(engine_name: str) -> str:
        """Normalize an internal engine name to 'cloud' or 'local' for UI visibility."""
        low = (engine_name or "").strip().lower()
        if low in ("gemini", "cloud"):
            return "cloud"
        if low in ("blocked", "offline"):
            return "blocked"
        return "local"

