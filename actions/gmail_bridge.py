"""
Strictly read-only Gmail Google Apps Script bridge for Friday.
Supports reading unread emails, searching Gmail, and passphrase-protected health checks
with zero write/send/delete operations and zero secrets committed to Git.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
from pathlib import Path
from typing import Any

import aiohttp

logger = logging.getLogger("friday.gmail")

_GS_FILE = Path(__file__).resolve().with_name("gmail_bridge.gs")


def get_gmail_script_url() -> str:
    return (os.environ.get("GMAIL_SCRIPT_URL") or "").strip()


def get_gmail_script_secret() -> str:
    return (os.environ.get("GMAIL_SCRIPT_SECRET") or "").strip()


def generate_gmail_passphrase() -> str:
    """Generate a high-entropy URL-safe passphrase for FRIDAY_SECRET."""
    return secrets.token_urlsafe(24)


def is_gmail_configured() -> bool:
    url = get_gmail_script_url()
    return url.startswith("https://") and "/exec" in url


def get_apps_script_source() -> str:
    if _GS_FILE.is_file():
        return _GS_FILE.read_text(encoding="utf-8")
    return ""


async def gmail_request(
    act: str,
    params: dict[str, Any] | None = None,
    url: str = "",
) -> dict[str, Any]:
    """Send a read-only JSON query to the deployed Gmail Apps Script Web App."""
    if act not in ("test", "gmail_list_unread", "gmail_search"):
        return {"status": "error", "error": f"Blocked non-read-only Gmail action: {act}"}

    target = (url or get_gmail_script_url()).strip()
    if not target:
        return {"status": "error", "error": "GMAIL_SCRIPT_URL is not configured."}

    secret = get_gmail_script_secret()
    if not secret:
        return {"status": "error", "error": "Generate or set Gmail Passphrase (GMAIL_SCRIPT_SECRET) first."}

    payload: dict[str, Any] = {
        "action": act,
        "params": params or {},
        "secret": secret,
    }

    timeout = aiohttp.ClientTimeout(total=20, sock_connect=10, sock_read=15)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(target, json=payload, allow_redirects=True) as resp:
                raw_text = await resp.text(errors="replace")
                if resp.status >= 400:
                    return {"status": "error", "error": f"HTTP {resp.status} from Gmail bridge"}
                try:
                    return json.loads(raw_text)
                except Exception:
                    if "<html" in raw_text.lower():
                        return {
                            "status": "error",
                            "error": "Gmail bridge returned an HTML sign-in page. Deploy the Apps Script Web App with 'Who has access: Anyone'.",
                        }
                    return {"status": "error", "error": f"Invalid JSON from Gmail bridge: {raw_text[:120]}"}
    except Exception as exc:
        logger.warning(f"Gmail bridge request failed ({act}): {exc}")
        return {"status": "error", "error": str(exc)}


async def test_gmail_connection(url: str = "") -> dict[str, Any]:
    return await gmail_request("test", {}, url=url)


def _format_email_items(emails: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in emails:
        sender = str(item.get("from", "Unknown")).split("<")[0].strip().strip('"') or str(item.get("from", ""))
        subj = str(item.get("subject", "(No subject)")).strip()
        snip = str(item.get("snippet", "")).strip()
        entry = f"{sender}: {subj}"
        if snip:
            entry += f" — {snip[:110]}"
        parts.append(entry)
    return "; ".join(parts)


async def read_gmail(limit: int = 5, query: str = "", sender: str = "") -> str:
    """Read unread emails or search Gmail via the read-only Apps Script bridge."""
    n = max(1, min(10, int(limit)))
    if query.strip() or sender.strip():
        res = await gmail_request(
            "gmail_search",
            {"query": query.strip(), "from": sender.strip(), "limit": n},
        )
        if res.get("status") != "success":
            return f"Gmail search failed: {res.get('error', 'unknown error')}"
        emails = res.get("data", {}).get("emails") or []
        if not emails:
            label = sender.strip() or query.strip()
            return f"No Gmail messages found matching {label}."
        return f"Found {len(emails)} matching emails: {_format_email_items(emails)}"

    res = await gmail_request("gmail_list_unread", {"limit": n})
    if res.get("status") != "success":
        return f"Could not read Gmail: {res.get('error', 'unknown error')}"
    data = res.get("data") or {}
    emails = data.get("emails") or []
    total = data.get("totalUnread", len(emails))
    if not emails:
        return "You have no unread Gmail messages."
    return f"You have {total} unread emails in Gmail. Latest: {_format_email_items(emails)}"
