"""
macOS Hardware & Utility Controls.
Caffeinate, Wi-Fi, Lock Screen, Sleep Display, Trash, Eject, Desktop Cleanup, Folders.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
from pathlib import Path

from typing import Any

from actions.mac_actions import (
    VerificationResult,
    _as_quote,
    action,
    aexec_tracked,
    is_action_error_result,
    run_tracked_subprocess,
    verifier,
)

logger = logging.getLogger("friday.utilities")

_FOLDER_MAPPING = {
    "downloads": "~/Downloads",
    "desktop": "~/Desktop",
    "documents": "~/Documents",
    "applications": "/Applications",
    "home": "~",
}


def _resolve_folder_path(folder: str = "Downloads") -> Path:
    raw = str(folder or "Downloads").strip()
    mapped = _FOLDER_MAPPING.get(raw.lower(), raw)
    return Path(os.path.expanduser(mapped))


def _osascript(script: str, timeout: int = 10) -> str:
    _, out, err = run_tracked_subprocess(
        ["osascript", "-e", script],
        timeout=timeout,
        subprocess_mod=subprocess,
    )
    return (str(out or "") or str(err or "")).strip()


async def _aosascript(script: str, timeout: int = 10) -> str:
    _, out, err = await aexec_tracked(
        ["osascript", "-e", script],
        timeout=timeout,
        subprocess_mod=subprocess,
    )
    return (str(out or "") or str(err or "")).strip()


async def _is_folder_open_in_finder(target_path: Path) -> bool:
    """Verify whether Finder currently has a window pointing to target_path."""
    resolved = str(target_path.resolve())
    with_slash = resolved.rstrip("/") + "/"
    no_slash = resolved.rstrip("/") or "/"
    script = (
        'tell application "Finder"\n'
        '  if (count of windows) = 0 then return "false"\n'
        '  repeat with w in windows\n'
        '    try\n'
        '      set p to POSIX path of (target of w as alias)\n'
        f'      if p is "{_as_quote(with_slash)}" or p is "{_as_quote(no_slash)}" then return "true"\n'
        '    end try\n'
        '  end repeat\n'
        '  return "false"\n'
        'end tell'
    )
    out = await _aosascript(script, timeout=10)
    return out.strip().lower() == "true"


@action("keep_awake", idempotent=False)
async def keep_awake(minutes: int = 60, stop: bool = False, **_) -> str:
    """Keep Mac awake for N minutes using caffeinate (or stop caffeinate)."""
    await aexec_tracked(["killall", "caffeinate"], timeout=5, subprocess_mod=subprocess)
    if stop or int(minutes) <= 0:
        return "Stopped keep-awake timer."

    secs = int(minutes) * 60
    subprocess.Popen(
        ["caffeinate", "-dimsu", "-t", str(secs)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return f"Keeping Mac awake for {minutes} minutes."


@verifier("keep_awake")
async def verify_keep_awake(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify caffeinate process state matches start or stop."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    code, _, _ = await aexec_tracked(["pgrep", "-x", "caffeinate"], timeout=5, subprocess_mod=subprocess)
    running = code == 0
    if result.startswith("Stopped"):
        return VerificationResult(
            verified=not running,
            detail="Verified caffeinate stopped." if not running else "caffeinate is still running.",
            retryable=False,
        )
    return VerificationResult(
        verified=running,
        detail="Verified caffeinate is running." if running else "caffeinate process is not running.",
        retryable=False,
    )


@action("toggle_wifi", idempotent=False)
async def toggle_wifi(state: str | bool = "toggle", **_) -> str:
    """Turn Wi-Fi on, off, or toggle it (accepts booleans or strings)."""
    if isinstance(state, bool):
        target = "on" if state else "off"
    else:
        target = str(state).lower().strip()
        if target in ("true", "enable", "enabled"):
            target = "on"
        elif target in ("false", "disable", "disabled"):
            target = "off"

    if target == "toggle":
        _, stdout, _ = await aexec_tracked(["networksetup", "-getairportpower", "en0"], timeout=5, subprocess_mod=subprocess)
        is_on = "On" in str(stdout or "")
        target = "off" if is_on else "on"

    if target not in ("on", "off"):
        return f"Invalid Wi-Fi state: {state}"

    code, out, err = await aexec_tracked(
        ["networksetup", "-setairportpower", "en0", target],
        timeout=5,
        subprocess_mod=subprocess,
    )
    if code != 0:
        return f"Could not set Wi-Fi {target}: {(str(err or '') or str(out or '')).strip()}"
    return f"Wi-Fi turned {target}."


@verifier("toggle_wifi")
async def verify_toggle_wifi(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify Wi-Fi airport power state matches requested on/off state."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    code, stdout, _ = await aexec_tracked(
        ["networksetup", "-getairportpower", "en0"],
        timeout=5,
        subprocess_mod=subprocess,
    )
    if code != 0:
        return VerificationResult(verified=False, detail="Could not read Wi-Fi power state.", retryable=False)
    expected_on = "turned on" in result.lower()
    actual_on = "on" in str(stdout or "").lower()
    ok = actual_on == expected_on
    return VerificationResult(
        verified=ok,
        detail=f"Verified Wi-Fi {'on' if actual_on else 'off'}." if ok else f"Wi-Fi power mismatch: {str(stdout or '').strip()}",
        retryable=False,
    )


@action("lock_screen", risk="sensitive", idempotent=False)
async def lock_screen(**_) -> str:
    """Lock the Mac screen immediately."""
    await aexec_tracked(
        ["osascript", "-e", 'tell application "System Events" to keystroke "q" using {control down, command down}'],
        timeout=5,
        subprocess_mod=subprocess,
    )
    return "Screen locked."


@action("sleep_display", risk="sensitive", idempotent=False)
async def sleep_display(**_) -> str:
    """Put the display to sleep."""
    code, out, err = await aexec_tracked(["pmset", "displaysleepnow"], timeout=5, subprocess_mod=subprocess)
    if code != 0:
        return f"Could not sleep display: {(str(err or '') or str(out or '')).strip()}"
    return "Display sleeping."


@action("empty_trash", risk="destructive", idempotent=False)
async def empty_trash(**_) -> str:
    """Empty the macOS Trash via Finder."""
    code, _, err = await aexec_tracked(
        ["osascript", "-e", 'tell application "Finder" to empty the trash'],
        timeout=30,
        subprocess_mod=subprocess,
    )
    if code != 0:
        return f"Could not empty Trash: {str(err or '').strip()}"
    return "Trash emptied."


@verifier("empty_trash")
async def verify_empty_trash(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify Finder Trash has 0 items after empty_trash."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    out = await _aosascript('tell application "Finder" to return (count of items of trash) as string', timeout=10)
    if out.strip() == "0":
        return VerificationResult(verified=True, detail="Verified Trash is empty.")
    return VerificationResult(
        verified=False,
        detail=f"Could not verify empty Trash (Finder reported: {out or 'empty'}).",
        retryable=False,
    )


@action("eject_drives", risk="destructive", idempotent=False)
async def eject_drives(**_) -> str:
    """Eject all ejectable external drives."""
    code, _, err = await aexec_tracked(
        ["osascript", "-e", 'tell application "Finder" to eject (every disk whose ejectable is true)'],
        timeout=15,
        subprocess_mod=subprocess,
    )
    if code != 0:
        return f"Could not eject drives: {str(err or '').strip()}"
    return "Ejected all external drives."


@action("cleanup_screenshots", idempotent=False)
async def cleanup_screenshots(**_) -> str:
    """Move Desktop screenshots into ~/Desktop/Screenshots."""
    desktop = Path.home() / "Desktop"
    target_dir = desktop / "Screenshots"
    target_dir.mkdir(exist_ok=True)

    moved = 0
    for item in desktop.iterdir():
        if item.is_file() and item.suffix.lower() in (".png", ".jpg"):
            name_lower = item.name.lower()
            if name_lower.startswith(("screenshot", "screen shot")):
                dest = target_dir / item.name
                shutil.move(str(item), str(dest))
                moved += 1

    if moved == 0:
        return "No screenshots found on Desktop to move."
    return f"Moved {moved} screenshot{'s' if moved != 1 else ''} to Desktop/Screenshots."


@verifier("cleanup_screenshots")
async def verify_cleanup_screenshots(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify no Desktop screenshots remain outside Desktop/Screenshots."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    desktop = Path.home() / "Desktop"
    if not desktop.exists():
        return VerificationResult(verified=True, detail=result)
    remaining = [
        item.name
        for item in desktop.iterdir()
        if item.is_file()
        and item.suffix.lower() in (".png", ".jpg")
        and item.name.lower().startswith(("screenshot", "screen shot"))
    ]
    if remaining:
        return VerificationResult(
            verified=False,
            detail=f"Screenshots still on Desktop: {', '.join(remaining[:5])}.",
            retryable=False,
        )
    return VerificationResult(verified=True, detail="Verified Desktop screenshots cleaned up.")


@action("open_folder", risk="safe", idempotent=True)
async def open_folder(folder: str = "Downloads", **_) -> str:
    """Open a common macOS folder in Finder."""
    target_path = _resolve_folder_path(folder)
    if not target_path.exists():
        return f"Could not open folder {target_path}: folder does not exist."
    code, _, err = await aexec_tracked(["open", str(target_path)], timeout=5, subprocess_mod=subprocess)
    if code != 0:
        return f"Could not open folder {target_path}: {str(err or '').strip()}"
    return f"Opened {folder}."


@verifier("open_folder")
async def verify_open_folder(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify the folder exists and is open in a Finder window."""
    folder = str(params.get("folder", "Downloads"))
    target_path = _resolve_folder_path(folder)
    if not target_path.is_dir():
        return VerificationResult(
            verified=False,
            detail=f"Folder does not exist: {target_path}",
            retryable=False,
        )
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=True)
    if await _is_folder_open_in_finder(target_path):
        return VerificationResult(verified=True, detail=f"Verified {target_path} is open in Finder.")
    return VerificationResult(
        verified=False,
        detail=f"Folder '{target_path}' is not open in Finder.",
        retryable=True,
    )

