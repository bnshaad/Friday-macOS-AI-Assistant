"""
Native Apple App Bridges — Notes, Reminders, Calendar, Mail.
Inspired by JioCreates/Finn & ashwinsingh2007/J.A.R.V.I.S.
"""

from __future__ import annotations

import asyncio
import logging
import re
import subprocess
import urllib.parse

from actions.mac_actions import (
    VerificationResult,
    _has_osascript_error,
    action,
    aexec_tracked,
    is_action_error_result,
    is_app_running,
    run_tracked_subprocess,
    verifier,
)

logger = logging.getLogger("friday.apple_apps")


def _esc(text: str) -> str:
    cleaned = re.sub(r"[\x00-\x09\x0b-\x1f\x7f]", " ", str(text or ""))
    return cleaned.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _osascript(script: str, timeout: int = 15) -> str:
    _, out, err = run_tracked_subprocess(
        ["osascript", "-e", script],
        timeout=timeout,
        subprocess_mod=subprocess,
    )
    return (str(out or "") or str(err or "")).strip()


async def _aosascript(script: str, timeout: int = 15) -> str:
    _, out, err = await aexec_tracked(
        ["osascript", "-e", script],
        timeout=timeout,
        subprocess_mod=subprocess,
    )
    return (str(out or "") or str(err or "")).strip()


def _resolve_note_fields(title: str = "Voice Note", body: str = "") -> tuple[str, str]:
    content = body.strip() or title.strip()
    note_title = title.strip() if body.strip() else "Voice Note"
    return note_title, content


async def _verify_note_exists(note_title: str, content_snippet: str = "") -> bool:
    """Verify a matching note exists in Apple Notes via AppleScript."""
    safe_title = _esc(note_title)
    safe_snippet = _esc(content_snippet[:80])
    if safe_snippet and note_title == "Voice Note":
        check_expr = (
            f'exists (first note whose name is "{safe_title}" '
            f'and (plaintext contains "{safe_snippet}" or body contains "{safe_snippet}"))'
        )
    else:
        check_expr = f'exists (first note whose name is "{safe_title}")'
    script = (
        'tell application "Notes"\n'
        '  try\n'
        f'    return ({check_expr}) as string\n'
        '  on error\n'
        '    return "false"\n'
        '  end try\n'
        'end tell'
    )
    out = await _aosascript(script, timeout=15)
    return out.strip().lower() == "true"


async def _verify_reminder_exists(title: str, list_name: str = "Reminders") -> bool:
    """Verify an uncompleted reminder with the given title exists in Apple Reminders."""
    safe_title = _esc(title.strip())
    safe_list = _esc(list_name)
    script = (
        'tell application "Reminders"\n'
        '  try\n'
        f'    return (exists (first reminder of list "{safe_list}" whose name is "{safe_title}" and completed is false)) as string\n'
        '  on error\n'
        '    try\n'
        f'      return (exists (first reminder whose name is "{safe_title}" and completed is false)) as string\n'
        '    on error\n'
        '      return "false"\n'
        '    end try\n'
        '  end try\n'
        'end tell'
    )
    out = await _aosascript(script, timeout=15)
    return out.strip().lower() == "true"


@action("add_note", idempotent=False)
async def add_note(title: str = "Voice Note", body: str = "", **_) -> str:
    """Create a note in Apple Notes."""
    note_title, content = _resolve_note_fields(title, body)
    if not content:
        return "Could not create note: no note content provided."
    html_body = f"<h1>{_esc(note_title)}</h1><p>{_esc(content)}</p>"
    script = (
        f'tell application "Notes" to make new note at folder "Notes" '
        f'with properties {{body:"{html_body}"}}'
    )
    out = await _aosascript(script)
    if _has_osascript_error(out):
        return f"Could not create note: {out}"
    return f"Saved note: {note_title}."


@verifier("add_note")
async def verify_add_note(params: dict[str, object], result: str) -> VerificationResult:
    """Verify-only check for add_note (non-idempotent; never retried)."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    note_title, content = _resolve_note_fields(
        str(params.get("title", "Voice Note")),
        str(params.get("body", "")),
    )
    if await _verify_note_exists(note_title, content):
        return VerificationResult(verified=True, detail=f"Verified note '{note_title}' in Notes.")
    return VerificationResult(
        verified=False,
        detail=f"Note '{note_title}' was not found in Apple Notes.",
        retryable=False,
    )


@action("add_reminder", idempotent=False)
async def add_reminder(title: str = "", list_name: str = "Reminders", **_) -> str:
    """Create a reminder in Apple Reminders."""
    if not title.strip():
        return "No reminder text provided."
    safe_title = _esc(title.strip())
    safe_list = _esc(list_name)
    script = (
        f'tell application "Reminders"\n'
        f'  try\n'
        f'    tell list "{safe_list}" to make new reminder with properties {{name:"{safe_title}"}}\n'
        f'  on error\n'
        f'    make new reminder with properties {{name:"{safe_title}"}}\n'
        f'  end try\n'
        f'end tell'
    )
    out = await _aosascript(script)
    if _has_osascript_error(out):
        return f"Could not add reminder: {out}"
    return f"Reminder added: {title.strip()}."


@verifier("add_reminder")
async def verify_add_reminder(params: dict[str, object], result: str) -> VerificationResult:
    """Verify-only check for add_reminder (non-idempotent; never retried)."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    title = str(params.get("title", "")).strip()
    list_name = str(params.get("list_name", "Reminders"))
    if not title:
        return VerificationResult(verified=False, detail="No reminder text provided.", retryable=False)
    if await _verify_reminder_exists(title, list_name):
        return VerificationResult(verified=True, detail=f"Verified reminder '{title}' in Reminders.")
    return VerificationResult(
        verified=False,
        detail=f"Reminder '{title}' was not found in Apple Reminders.",
        retryable=False,
    )


@action("get_calendar")
async def get_calendar(when: str = "today", **_) -> str:
    """Read today's or tomorrow's events from Apple Calendar."""
    day_offset = 1 if "tomorrow" in when.lower() else 0
    script = f'''
    set targetDate to (current date) + ({day_offset} * days)
    set startOfDay to targetDate - (time of targetDate)
    set endOfDay to startOfDay + (1 * days) - 1
    set outputList to {{}}
    tell application "Calendar"
        repeat with cal in calendars
            try
                set evs to (every event of cal whose start date >= startOfDay and start date <= endOfDay)
                repeat with ev in evs
                    set evTime to time string of (start date of ev)
                    set end of outputList to (summary of ev & " at " & evTime)
                end repeat
            end try
        end repeat
    end tell
    if (count of outputList) = 0 then
        return "No events scheduled."
    end if
    set AppleScript's text item delimiters to "; "
    return outputList as string
    '''
    out = await _aosascript(script, timeout=20)
    return out or "No events scheduled."


@action("read_mail")
async def read_mail(limit: int = 5, query: str = "", sender: str = "", **_) -> str:
    """Read unread emails or search Gmail (Apps Script bridge if configured, else Apple Mail)."""
    from actions.gmail_bridge import is_gmail_configured, read_gmail

    if is_gmail_configured():
        return await read_gmail(limit=limit, query=query, sender=sender)

    n = max(1, min(10, int(limit)))
    script = f'''
    tell application "Mail"
        set unreadMsgs to (messages of inbox whose read status is false)
        set msgCount to count of unreadMsgs
        if msgCount = 0 then return "You have no unread emails."
        set maxShow to {n}
        if msgCount < maxShow then set maxShow to msgCount
        set outList to {{}}
        repeat with i from 1 to maxShow
            set m to item i of unreadMsgs
            set end of outList to ((sender of m) & ": " & (subject of m))
        end repeat
        set AppleScript's text item delimiters to "; "
        return (msgCount as string) & " unread. Latest: " & (outList as string)
    end tell
    '''
    out = await _aosascript(script, timeout=20)
    return out or "Could not read Mail."


@action("draft_mail", idempotent=False)
async def draft_mail(
    to: str = "",
    subject: str = "",
    body: str = "",
    provider: str = "gmail",
    **_,
) -> str:
    """Open a pre-filled email draft in Gmail (Safari) or Apple Mail."""
    if provider.lower() == "mail":
        script = f'''
        tell application "Mail"
            set newMsg to make new outgoing message with properties {{subject:"{_esc(subject)}", content:"{_esc(body)}", visible:true}}
            if "{_esc(to)}" is not "" then
                tell newMsg to make new to recipient at end of to recipients with properties {{address:"{_esc(to)}"}}
            end if
            activate
        end tell
        '''
        out = await _aosascript(script)
        if _has_osascript_error(out):
            return f"Could not draft in Mail: {out}"
        return f"Opened Mail draft to {to or 'recipient'}."

    # Default: open Gmail compose directly in Safari with pre-filled fields
    params = {"view": "cm", "fs": "1"}
    if to:
        params["to"] = to
    if subject:
        params["su"] = subject
    if body:
        params["body"] = body
    url = "https://mail.google.com/mail/?" + urllib.parse.urlencode(params)
    code, _, err = await aexec_tracked(
        ["open", "-a", "Safari", url],
        timeout=10,
        subprocess_mod=subprocess,
    )
    if code != 0:
        return f"Could not open Gmail compose in Safari: {str(err or '').strip()}"
    return f"Opened Gmail compose in Safari{f' to {to}' if to else ''}."


@verifier("draft_mail")
async def verify_draft_mail(params: dict[str, object], result: str) -> VerificationResult:
    """Verify-only check that the target mail client is running after draft_mail."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    app_name = "Mail" if str(params.get("provider", "gmail")).lower() == "mail" else "Safari"
    if await is_app_running(app_name):
        return VerificationResult(verified=True, detail=f"Verified {app_name} is open for draft.")
    return VerificationResult(
        verified=False,
        detail=f"{app_name} is not running after draft_mail.",
        retryable=False,
    )

