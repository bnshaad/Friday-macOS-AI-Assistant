"""
Window Tiling & Workspace Layouts (AXUIElement + NSScreen).
Inspired by Rectangle & Raycast Window Management.
"""

from __future__ import annotations

import asyncio
import logging
import subprocess
from typing import Any

from actions.mac_actions import (
    VerificationResult,
    _resolve_app_name,
    action,
    is_action_error_result,
    verifier,
)

logger = logging.getLogger("friday.tiling")


def _get_screen_bounds() -> tuple[float, float, float, float]:
    """Return (x, y, width, height) of the main screen's usable area in AX coordinates."""
    import AppKit
    screens = AppKit.NSScreen.screens()
    primary = screens[0]
    main = AppKit.NSScreen.mainScreen() or primary
    full_h = primary.frame().size.height
    vf = main.visibleFrame()
    # Convert Cocoa bottom-left origin to Quartz/AX top-left origin
    ax_x = float(vf.origin.x)
    ax_y = float(full_h - (vf.origin.y + vf.size.height))
    return ax_x, ax_y, float(vf.size.width), float(vf.size.height)


def _target_frame_for_position(
    position: str,
    bounds: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    """Compute target (x, y, w, h) rectangle for a named snap position."""
    sx, sy, sw, sh = bounds
    pos = position.lower().strip()
    frames: dict[str, tuple[float, float, float, float]] = {
        "left": (sx, sy, sw / 2, sh),
        "right": (sx + sw / 2, sy, sw / 2, sh),
        "top": (sx, sy, sw, sh / 2),
        "bottom": (sx, sy + sh / 2, sw, sh / 2),
        "center": (sx + sw * 0.125, sy + sh * 0.1, sw * 0.75, sh * 0.8),
        "full": (sx, sy, sw, sh),
        "maximize": (sx, sy, sw, sh),
    }
    return frames.get(pos)


def _frames_match(
    actual: tuple[float, float, float, float],
    expected: tuple[float, float, float, float],
    tolerance: float = 30.0,
) -> bool:
    """Return True if an AX window frame matches target coordinates within tolerance."""
    return all(abs(a - e) <= tolerance for a, e in zip(actual, expected))


def _extract_ax_window_frame(win: Any) -> tuple[float, float, float, float] | None:
    """Read (x, y, width, height) from an AXWindow element via AXPosition and AXSize."""
    import ApplicationServices as AS

    err_p, pos_val = AS.AXUIElementCopyAttributeValue(win, "AXPosition", None)
    err_s, size_val = AS.AXUIElementCopyAttributeValue(win, "AXSize", None)
    if err_p != 0 or err_s != 0 or pos_val is None or size_val is None:
        return None
    ok_p, pt = AS.AXValueGetValue(pos_val, AS.kAXValueCGPointType, None)
    ok_s, sz = AS.AXValueGetValue(size_val, AS.kAXValueCGSizeType, None)
    if not ok_p or not ok_s or pt is None or sz is None:
        return None
    return float(pt.x), float(pt.y), float(sz.width), float(sz.height)


def _get_front_window_frame() -> tuple[str, tuple[float, float, float, float] | None]:
    """Return (front_app_name, (x, y, w, h)) using macOS Accessibility APIs."""
    import AppKit
    import ApplicationServices as AS

    if not AS.AXIsProcessTrusted():
        return "", None
    app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    if not app:
        return "", None
    app_name = str(app.localizedName() or "")
    ax_app = AS.AXUIElementCreateApplication(app.processIdentifier())
    err, win = AS.AXUIElementCopyAttributeValue(ax_app, "AXFocusedWindow", None)
    if err != 0 or win is None:
        return app_name, None
    return app_name, _extract_ax_window_frame(win)


def _get_app_window_frame(app_name: str) -> tuple[float, float, float, float] | None:
    """Return (x, y, w, h) for a running application's focused or main window."""
    import AppKit
    import ApplicationServices as AS
    from pathlib import Path

    if not AS.AXIsProcessTrusted():
        return None
    needle = _resolve_app_name(app_name).lower()
    raw_needle = app_name.strip().lower()
    ws = AppKit.NSWorkspace.sharedWorkspace()
    target_app = None
    for app in ws.runningApplications():
        if hasattr(app, "isTerminated") and app.isTerminated():
            continue
        loc = str(app.localizedName() or "").strip().lower()
        stem = ""
        bundle_url = app.bundleURL() if hasattr(app, "bundleURL") else None
        if bundle_url is not None and bundle_url.path():
            stem = Path(str(bundle_url.path())).stem.lower()
        if needle in (loc, stem) or raw_needle in (loc, stem):
            target_app = app
            break
    if target_app is None:
        return None
    ax_app = AS.AXUIElementCreateApplication(target_app.processIdentifier())
    for attr in ("AXFocusedWindow", "AXMainWindow"):
        err, win = AS.AXUIElementCopyAttributeValue(ax_app, attr, None)
        if err == 0 and win is not None:
            frame = _extract_ax_window_frame(win)
            if frame is not None:
                return frame
    err, wins = AS.AXUIElementCopyAttributeValue(ax_app, "AXWindows", None)
    if err == 0 and wins:
        return _extract_ax_window_frame(wins[0])
    return None


def _set_front_window_frame(x: float, y: float, w: float, h: float) -> str:
    import AppKit
    import ApplicationServices as AS

    if not AS.AXIsProcessTrusted():
        return (
            "Accessibility permission required for window tiling. "
            "Enable Terminal/Python in System Settings > Privacy & Security > Accessibility."
        )

    app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    if not app:
        return "No active application."

    ax_app = AS.AXUIElementCreateApplication(app.processIdentifier())
    err, win = AS.AXUIElementCopyAttributeValue(ax_app, "AXFocusedWindow", None)
    if err != 0 or win is None:
        return f"No focused window in {app.localizedName()}."

    pos_val = AS.AXValueCreate(AS.kAXValueCGPointType, (x, y))
    size_val = AS.AXValueCreate(AS.kAXValueCGSizeType, (w, h))
    err_pos = AS.AXUIElementSetAttributeValue(win, "AXPosition", pos_val)
    err_size = AS.AXUIElementSetAttributeValue(win, "AXSize", size_val)
    if err_pos != 0 or err_size != 0:
        return f"Could not snap {app.localizedName()} (AX error {err_pos}/{err_size})."
    return f"Snapped {app.localizedName()}."


@action("snap_window", risk="safe", idempotent=True)
async def snap_window(position: str = "center", **_) -> str:
    """Snap the frontmost window (left, right, top, bottom, center, full)."""
    bounds = _get_screen_bounds()
    pos = position.lower().strip()
    rect = _target_frame_for_position(pos, bounds)

    if rect is None:
        valid = ("left", "right", "top", "bottom", "center", "full", "maximize")
        return f"Unknown snap position '{position}'. Use: {', '.join(valid)}"

    x, y, w, h = rect
    res = _set_front_window_frame(x, y, w, h)
    if res.startswith("Snapped"):
        return f"{res[:-1]} to {pos}."
    return res


@verifier("snap_window")
async def verify_snap_window(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify the frontmost window frame actually moved/resized to the requested tile."""
    if is_action_error_result(result):
        low = (result or "").lower()
        retryable = low.startswith("could not snap")
        return VerificationResult(verified=False, detail=result, retryable=retryable)

    pos = str(params.get("position", "center")).lower().strip()
    bounds = _get_screen_bounds()
    expected = _target_frame_for_position(pos, bounds)
    if expected is None:
        return VerificationResult(verified=False, detail=f"Unknown snap position '{pos}'.", retryable=False)

    app_name, actual = await asyncio.to_thread(_get_front_window_frame)
    if actual is None:
        return VerificationResult(
            verified=False,
            detail="Could not read focused window frame after snap_window.",
            retryable=True,
        )
    if _frames_match(actual, expected):
        return VerificationResult(verified=True, detail=f"Verified {app_name or 'window'} snapped to {pos}.")
    return VerificationResult(
        verified=False,
        detail=f"Window frame {actual} did not match '{pos}' target {expected}.",
        retryable=True,
    )


@action("split_windows", risk="safe", idempotent=True)
async def split_windows(left_app: str = "", right_app: str = "", **_) -> str:
    """Arrange two apps side-by-side (left half and right half)."""
    if not left_app or not right_app:
        return "Provide both left_app and right_app for split screen."

    sx, sy, sw, sh = _get_screen_bounds()
    l_name = _resolve_app_name(left_app)
    r_name = _resolve_app_name(right_app)

    l_proc = await asyncio.to_thread(subprocess.run, ["open", "-a", l_name], capture_output=True, text=True)
    if l_proc.returncode != 0:
        return f"Could not open {l_name} for split screen."
    await asyncio.sleep(0.25)
    l_res = _set_front_window_frame(sx, sy, sw / 2, sh)
    if "Accessibility permission" in l_res:
        return l_res
    if not l_res.startswith("Snapped"):
        return f"Split screen failed for {l_name}: {l_res}"

    r_proc = await asyncio.to_thread(subprocess.run, ["open", "-a", r_name], capture_output=True, text=True)
    if r_proc.returncode != 0:
        return f"Could not open {r_name} for split screen."
    await asyncio.sleep(0.25)
    r_res = _set_front_window_frame(sx + sw / 2, sy, sw / 2, sh)
    if "Accessibility permission" in r_res:
        return r_res
    if not r_res.startswith("Snapped"):
        return f"Split screen failed for {r_name}: {r_res}"

    return f"Split screen: {l_name} (left) and {r_name} (right)."


@verifier("split_windows")
async def verify_split_windows(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify both split-screen applications have windows positioned in left/right halves."""
    if is_action_error_result(result):
        low = (result or "").lower()
        permanent = (
            low.startswith("provide both")
            or low.startswith("accessibility permission")
            or low.startswith("could not open")
            or low.startswith("action failed:")
        )
        return VerificationResult(verified=False, detail=result, retryable=not permanent)

    left_app = str(params.get("left_app", "")).strip()
    right_app = str(params.get("right_app", "")).strip()
    if not left_app or not right_app:
        return VerificationResult(verified=False, detail="Provide both left_app and right_app.", retryable=False)

    sx, sy, sw, sh = _get_screen_bounds()
    l_name = _resolve_app_name(left_app)
    r_name = _resolve_app_name(right_app)
    l_expected = (sx, sy, sw / 2, sh)
    r_expected = (sx + sw / 2, sy, sw / 2, sh)

    l_actual = await asyncio.to_thread(_get_app_window_frame, l_name)
    r_actual = await asyncio.to_thread(_get_app_window_frame, r_name)
    if l_actual is None or not _frames_match(l_actual, l_expected):
        return VerificationResult(
            verified=False,
            detail=f"Left window for {l_name} frame {l_actual} did not match {l_expected}.",
            retryable=True,
        )
    if r_actual is None or not _frames_match(r_actual, r_expected):
        return VerificationResult(
            verified=False,
            detail=f"Right window for {r_name} frame {r_actual} did not match {r_expected}.",
            retryable=True,
        )
    return VerificationResult(verified=True, detail=f"Verified split screen: {l_name} and {r_name}.")

