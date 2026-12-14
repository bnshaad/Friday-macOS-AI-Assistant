"""
macOS Accessibility Tree (`AXUIElement`) actions & Active-App Context.
Inspired by Jeomon/MacOS-Use & per-simmons/voice-os.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from actions.mac_actions import action

logger = logging.getLogger("friday.accessibility")

_SECRET_REDACTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:sk|pk)-[0-9A-Za-z\-_]{16,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/=]{12,}", re.I), "Bearer [REDACTED_TOKEN]"),
    (
        re.compile(r"(?im)\b(api[_-]?key|secret|password|passwd|token)\s*[:=]\s*[\"']?([^\s\"'\n]{4,})"),
        r"\1=[REDACTED]",
    ),
]


def filter_sensitive_context(text: str) -> tuple[str, list[str]]:
    """Redact credentials/secrets from captured UI or OCR text and return triggered flags."""
    if not text:
        return "", []
    cleaned = text
    flags: list[str] = []
    for pat, repl in _SECRET_REDACTION_PATTERNS:
        if pat.search(cleaned):
            flags.append("redacted_secret")
            cleaned = pat.sub(repl, cleaned)
    return cleaned, sorted(set(flags))

_INTERACTIVE_ROLES = {
    "AXButton",
    "AXTextField",
    "AXTextArea",
    "AXSearchField",
    "AXLink",
    "AXMenuItem",
    "AXMenuBarItem",
    "AXCheckBox",
    "AXRadioButton",
    "AXPopUpButton",
    "AXTab",
}


def _ax_attr(el: Any, attr: str) -> Any:
    import ApplicationServices as AS
    err, val = AS.AXUIElementCopyAttributeValue(el, attr, None)
    return val if err == 0 else None


def get_active_app_context() -> dict[str, str]:
    """Return the frontmost application name and window title (Talon-style context)."""
    try:
        import AppKit
        import ApplicationServices as AS

        ws = AppKit.NSWorkspace.sharedWorkspace()
        app = ws.frontmostApplication()
        if not app:
            return {"app": "", "window": ""}

        app_name = str(app.localizedName() or "")
        win_title = ""
        if AS.AXIsProcessTrusted():
            ax_app = AS.AXUIElementCreateApplication(app.processIdentifier())
            win = _ax_attr(ax_app, "AXFocusedWindow")
            if win:
                win_title = str(_ax_attr(win, "AXTitle") or "")
        return {"app": app_name, "window": win_title}
    except Exception:
        return {"app": "", "window": ""}


def _collect_elements(
    root: Any,
    out: list[dict[str, Any]],
    max_elements: int = 50,
    depth: int = 0,
    max_depth: int = 8,
) -> None:
    if len(out) >= max_elements or depth > max_depth or root is None:
        return

    role = str(_ax_attr(root, "AXRole") or "")
    title = str(_ax_attr(root, "AXTitle") or "")
    desc = str(_ax_attr(root, "AXDescription") or "")
    placeholder = str(_ax_attr(root, "AXPlaceholderValue") or "")
    label = (title or desc or placeholder).strip()

    if role in _INTERACTIVE_ROLES and label:
        out.append({"role": role, "label": label, "element": root})

    children = _ax_attr(root, "AXChildren")
    if children:
        for child in children:
            if len(out) >= max_elements:
                break
            _collect_elements(child, out, max_elements, depth + 1, max_depth)


def _check_trusted() -> tuple[bool, str]:
    import ApplicationServices as AS
    if AS.AXIsProcessTrusted():
        return True, ""
    return False, (
        "Accessibility permission required. Enable Terminal/Python in "
        "System Settings > Privacy & Security > Accessibility."
    )


@action("ui_inspect")
async def ui_inspect(max_elements: int = 25, **_) -> str:
    """Inspect clickable buttons and text fields in the frontmost window."""
    ok, msg = _check_trusted()
    if not ok:
        return msg

    import AppKit
    import ApplicationServices as AS

    app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    if not app:
        return "No active application."

    ax_app = AS.AXUIElementCreateApplication(app.processIdentifier())
    win = _ax_attr(ax_app, "AXFocusedWindow") or ax_app
    elements: list[dict[str, Any]] = []
    _collect_elements(win, elements, max_elements=int(max_elements))

    if not elements:
        return f"No interactive UI elements exposed in {app.localizedName()}."

    lines = [f"{e['role'].replace('AX', '')}: {e['label']}" for e in elements]
    return f"UI elements in {app.localizedName()}:\n" + "\n".join(lines[:20])


@action("ui_click")
async def ui_click(target: str = "", **_) -> str:
    """Click a button, link, tab, or menu item by its visible label."""
    if not target.strip():
        return "No UI target provided to click."
    ok, msg = _check_trusted()
    if not ok:
        return msg

    import AppKit
    import ApplicationServices as AS

    app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    if not app:
        return "No active application."

    ax_app = AS.AXUIElementCreateApplication(app.processIdentifier())
    win = _ax_attr(ax_app, "AXFocusedWindow") or ax_app
    elements: list[dict[str, Any]] = []
    _collect_elements(win, elements, max_elements=80)

    needle = target.strip().lower()
    # Exact match first, then substring match
    match = next((e for e in elements if e["label"].lower() == needle), None)
    if not match:
        match = next((e for e in elements if needle in e["label"].lower()), None)
    if not match:
        return f"Could not find UI element matching '{target}' in {app.localizedName()}."

    err = AS.AXUIElementPerformAction(match["element"], "AXPress")
    if err != 0:
        return f"Failed to click '{match['label']}' (AX error {err})."
    return f"Clicked {match['label']}."


@action("ui_fill")
async def ui_fill(field: str = "", text: str = "", **_) -> str:
    """Fill a text field in the frontmost window by label (or focused field)."""
    if not text:
        return "No text provided to fill."
    ok, msg = _check_trusted()
    if not ok:
        return msg

    import AppKit
    import ApplicationServices as AS

    app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    if not app:
        return "No active application."

    ax_app = AS.AXUIElementCreateApplication(app.processIdentifier())
    target_el = None

    if field.strip():
        win = _ax_attr(ax_app, "AXFocusedWindow") or ax_app
        elements: list[dict[str, Any]] = []
        _collect_elements(win, elements, max_elements=80)
        needle = field.strip().lower()
        text_roles = {"AXTextField", "AXTextArea", "AXSearchField"}
        match = next(
            (e for e in elements if e["role"] in text_roles and needle in e["label"].lower()),
            None,
        )
        if match:
            target_el = match["element"]
    else:
        target_el = _ax_attr(ax_app, "AXFocusedUIElement")

    if target_el is None:
        return f"Could not find text field '{field}' in {app.localizedName()}."

    AS.AXUIElementSetAttributeValue(target_el, "AXFocused", True)
    err = AS.AXUIElementSetAttributeValue(target_el, "AXValue", text)
    if err != 0:
        return f"Could not set field value (AX error {err})."
    return f"Filled {field or 'focused field'}."


_TEXT_ROLES = {
    "AXStaticText",
    "AXTextArea",
    "AXTextField",
    "AXHeading",
    "AXLink",
    "AXButton",
    "AXCell",
    "AXMenuItem",
}


def get_visible_apps(limit: int = 12) -> list[str]:
    """Return names of visible regular GUI applications currently running."""
    try:
        import AppKit

        ws = AppKit.NSWorkspace.sharedWorkspace()
        apps: list[str] = []
        seen: set[str] = set()
        for app in ws.runningApplications():
            if app.activationPolicy() != 0 or app.isHidden():
                continue
            name = str(app.localizedName() or "").strip()
            if name and name not in seen:
                seen.add(name)
                apps.append(name)
            if len(apps) >= limit:
                break
        return apps
    except Exception:
        return []


def collect_visible_screen_text(max_chars: int = 2400) -> str:
    """Extract visible text snippets from the frontmost window via AXUIElement when permitted."""
    try:
        import AppKit
        import ApplicationServices as AS

        if not AS.AXIsProcessTrusted():
            return ""
        app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        if not app:
            return ""
        ax_app = AS.AXUIElementCreateApplication(app.processIdentifier())
        win = _ax_attr(ax_app, "AXFocusedWindow") or ax_app

        snippets: list[str] = []
        seen: set[str] = set()
        total_len = 0

        def _walk(node: Any, depth: int = 0, visited: list[int] | None = None) -> None:
            nonlocal total_len
            if node is None or depth > 9 or total_len >= max_chars:
                return
            counter = visited if visited is not None else [0]
            if counter[0] > 220:
                return
            counter[0] += 1

            role = str(_ax_attr(node, "AXRole") or "")
            if role in _TEXT_ROLES:
                for attr in ("AXValue", "AXTitle", "AXDescription"):
                    raw = _ax_attr(node, attr)
                    if isinstance(raw, str):
                        txt = " ".join(raw.split()).strip()
                        if txt and len(txt) >= 2 and txt not in seen:
                            seen.add(txt)
                            snippets.append(txt[:300])
                            total_len += min(len(txt), 300) + 1
                            break

            children = _ax_attr(node, "AXChildren")
            if children:
                for child in children[:60]:
                    if total_len >= max_chars or counter[0] > 220:
                        break
                    _walk(child, depth + 1, counter)

        _walk(win)
        raw = "\n".join(snippets)[:max_chars]
        cleaned, _ = filter_sensitive_context(raw)
        return cleaned
    except Exception:
        return ""


def get_selected_text(max_chars: int = 2400) -> str:
    """Return currently highlighted text from the focused UI element (never password fields)."""
    try:
        import AppKit
        import ApplicationServices as AS

        if not AS.AXIsProcessTrusted():
            return ""
        app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        if not app:
            return ""
        ax_app = AS.AXUIElementCreateApplication(app.processIdentifier())
        focused = _ax_attr(ax_app, "AXFocusedUIElement")
        if focused is None:
            return ""

        role = str(_ax_attr(focused, "AXRole") or "")
        subrole = str(_ax_attr(focused, "AXSubrole") or "")
        if "SecureText" in role or "SecureText" in subrole:
            return ""

        selected = _ax_attr(focused, "AXSelectedText")
        if not isinstance(selected, str) or not selected.strip():
            sel_range = _ax_attr(focused, "AXSelectedTextRange")
            if sel_range is not None:
                err, range_str = AS.AXUIElementCopyParameterizedAttributeValue(
                    focused, "AXStringForRange", sel_range, None
                )
                if err == 0 and isinstance(range_str, str):
                    selected = range_str
        if not isinstance(selected, str):
            return ""
        normalized = " ".join(selected.split()).strip()[:max_chars]
        cleaned, _ = filter_sensitive_context(normalized)
        return cleaned
    except Exception:
        return ""


def extract_text_from_image_ocr(image_path: str | Path, max_chars: int = 3500) -> str:
    """Run selective on-device macOS Vision OCR (VNRecognizeTextRequest) on an image file."""
    p = Path(image_path)
    if not p.is_file():
        return ""
    try:
        import Foundation
        import objc

        bundle = Foundation.NSBundle.bundleWithPath_("/System/Library/Frameworks/Vision.framework")
        if bundle is None or not bundle.load():
            return ""

        VNRecognizeTextRequest = objc.lookUpClass("VNRecognizeTextRequest")
        VNImageRequestHandler = objc.lookUpClass("VNImageRequestHandler")

        req = VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(0)  # Accurate
        req.setUsesLanguageCorrection_(True)

        handler = VNImageRequestHandler.alloc().initWithURL_options_(
            Foundation.NSURL.fileURLWithPath_(str(p)), {}
        )
        ok = handler.performRequests_error_([req], None)
        ok_bool = ok[0] if isinstance(ok, tuple) else bool(ok)
        if not ok_bool:
            return ""

        lines: list[str] = []
        total = 0
        for obs in req.results() or ():
            cands = obs.topCandidates_(1)
            if not cands:
                continue
            txt = str(cands[0].string() or "").strip()
            if not txt:
                continue
            lines.append(txt)
            total += len(txt) + 1
            if total >= max_chars:
                break
        cleaned, _ = filter_sensitive_context("\n".join(lines)[:max_chars])
        return cleaned
    except Exception as exc:
        logger.debug(f"Vision OCR failed: {exc}")
        return ""

