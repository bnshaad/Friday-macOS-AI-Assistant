"""
Global macOS Shortcut Manager for Friday.
Uses Carbon RegisterEventHotKey (works system-wide without Accessibility permission)
plus passive NSEvent monitors for optional Fn/Globe key & Escape speech-cancel.
"""

from __future__ import annotations

import ctypes
import logging
import threading
from typing import Callable

import AppKit
import objc

logger = logging.getLogger("friday.shortcuts")

_carbon = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")

_kEventClassKeyboard = 0x6B657962  # 'keyb'
_kEventHotKeyPressed = 5
_kEventHotKeyReleased = 6
_kEventParamDirectObject = 0x2D2D2D2D  # '----'
_typeEventHotKeyID = 0x686B6964  # 'hkid'

_CMD_KEY = 1 << 8
_SHIFT_KEY = 1 << 9
_OPTION_KEY = 1 << 11
_CONTROL_KEY = 1 << 12
_FN_FLAG = AppKit.NSEventModifierFlagFunction if hasattr(AppKit, "NSEventModifierFlagFunction") else (1 << 23)

_KEYCODES = {
    "space": 49,
    "escape": 53,
    "esc": 53,
    "f": 3,
    "p": 35,
    "v": 9,
    "c": 8,
    "d": 2,
    "r": 15,
    "s": 1,
}


class _EventTypeSpec(ctypes.Structure):
    _fields_ = [("eventClass", ctypes.c_uint32), ("eventKind", ctypes.c_uint32)]


class _EventHotKeyID(ctypes.Structure):
    _fields_ = [("signature", ctypes.c_uint32), ("id", ctypes.c_uint32)]


_HANDLER_PROC = ctypes.CFUNCTYPE(
    ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
)

_carbon.GetApplicationEventTarget.restype = ctypes.c_void_p
_carbon.InstallEventHandler.argtypes = [
    ctypes.c_void_p,
    _HANDLER_PROC,
    ctypes.c_uint32,
    ctypes.POINTER(_EventTypeSpec),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
]
_carbon.InstallEventHandler.restype = ctypes.c_int32
_carbon.RegisterEventHotKey.argtypes = [
    ctypes.c_uint32,
    ctypes.c_uint32,
    _EventHotKeyID,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_void_p),
]
_carbon.RegisterEventHotKey.restype = ctypes.c_int32
_carbon.UnregisterEventHotKey.argtypes = [ctypes.c_void_p]
_carbon.UnregisterEventHotKey.restype = ctypes.c_int32
_carbon.GetEventParameter.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.c_void_p,
]
_carbon.GetEventParameter.restype = ctypes.c_int32


def parse_shortcut(spec: str) -> tuple[int, int] | None:
    """Parse shortcut label like 'Option + Space' into (keycode, carbon_modifiers)."""
    text = (spec or "").strip().lower()
    if not text or text == "disabled" or "fn" in text:
        return None
    parts = [p.strip() for p in text.split("+") if p.strip()]
    if not parts:
        return None
    key_token = parts[-1]
    keycode = _KEYCODES.get(key_token)
    if keycode is None:
        return None
    mods = 0
    for mod in parts[:-1]:
        if mod in ("cmd", "command"):
            mods |= _CMD_KEY
        elif mod in ("opt", "option", "alt"):
            mods |= _OPTION_KEY
        elif mod in ("ctrl", "control"):
            mods |= _CONTROL_KEY
        elif mod in ("shift",):
            mods |= _SHIFT_KEY
    if mods == 0:
        return None
    return keycode, mods


class GlobalShortcutManager:
    """Registers global Carbon hotkeys + optional Fn/Escape Cocoa event monitors."""

    _SIG = 0x46524944  # 'FRID'

    def __init__(
        self,
        on_invoke: Callable[[], None],
        on_hold_start: Callable[[], None],
        on_hold_end: Callable[[], None],
        on_cancel: Callable[[], None],
        on_toggle_hud: Callable[[], None],
        on_paste_last: Callable[[], None],
        is_speaking: Callable[[], bool],
        on_reset_listening: Callable[[], None] | None = None,
    ) -> None:
        self.on_invoke = on_invoke
        self.on_hold_start = on_hold_start
        self.on_hold_end = on_hold_end
        self.on_cancel = on_cancel
        self.on_toggle_hud = on_toggle_hud
        self.on_paste_last = on_paste_last
        self.is_speaking = is_speaking
        self.on_reset_listening = on_reset_listening

        self._installed = False
        self._handler_ref = ctypes.c_void_p()
        self._handler_cb = None
        self._hotkey_refs: list[ctypes.c_void_p] = []
        self._id_actions: dict[int, str] = {}
        self._behavior = "toggle"
        self._use_fn_invoke = False
        self._escape_cancel = True
        self._fn_down = False
        self._global_mon = None
        self._local_mon = None

    def _ensure_handler(self) -> None:
        if self._installed:
            return

        def _callback(_next_handler, event_ref, _user_data) -> int:
            hk_id = _EventHotKeyID()
            err = _carbon.GetEventParameter(
                event_ref,
                _kEventParamDirectObject,
                _typeEventHotKeyID,
                None,
                ctypes.sizeof(hk_id),
                None,
                ctypes.byref(hk_id),
            )
            if err != 0:
                return 0
            kind = self._carbon_event_kind(event_ref)
            action = self._id_actions.get(int(hk_id.id))
            if not action:
                return 0
            if action == "invoke":
                if self._behavior == "hold":
                    if kind == _kEventHotKeyPressed:
                        self.on_hold_start()
                    elif kind == _kEventHotKeyReleased:
                        self.on_hold_end()
                elif kind == _kEventHotKeyPressed:
                    self.on_invoke()
            elif kind == _kEventHotKeyPressed:
                if action == "cancel":
                    self.on_cancel()
                elif action == "toggle_hud":
                    self.on_toggle_hud()
                elif action == "paste_last":
                    self.on_paste_last()
                elif action == "reset_listening" and self.on_reset_listening:
                    self.on_reset_listening()
            return 0

        self._handler_cb = _HANDLER_PROC(_callback)
        specs = (_EventTypeSpec * 2)(
            _EventTypeSpec(_kEventClassKeyboard, _kEventHotKeyPressed),
            _EventTypeSpec(_kEventClassKeyboard, _kEventHotKeyReleased),
        )
        target = _carbon.GetApplicationEventTarget()
        res = _carbon.InstallEventHandler(
            target, self._handler_cb, 2, specs, None, ctypes.byref(self._handler_ref)
        )
        if res == 0:
            self._installed = True
        else:
            logger.warning(f"InstallEventHandler failed with OSStatus {res}")

    @staticmethod
    def _carbon_event_kind(event_ref) -> int:
        _carbon.GetEventKind.argtypes = [ctypes.c_void_p]
        _carbon.GetEventKind.restype = ctypes.c_uint32
        return int(_carbon.GetEventKind(event_ref))

    def _clear_carbon_hotkeys(self) -> None:
        for ref in self._hotkey_refs:
            try:
                _carbon.UnregisterEventHotKey(ref)
            except Exception:
                pass
        self._hotkey_refs.clear()
        self._id_actions.clear()

    def _register_one(self, hk_id_num: int, action: str, spec: str) -> None:
        parsed = parse_shortcut(spec)
        if not parsed:
            return
        keycode, mods = parsed
        hk_id = _EventHotKeyID(self._SIG, hk_id_num)
        ref = ctypes.c_void_p()
        err = _carbon.RegisterEventHotKey(
            keycode, mods, hk_id, _carbon.GetApplicationEventTarget(), 0, ctypes.byref(ref)
        )
        if err == 0:
            self._hotkey_refs.append(ref)
            self._id_actions[hk_id_num] = action
            logger.info(f"Registered global hotkey: {spec} -> {action}")
        else:
            logger.warning(f"Could not register hotkey '{spec}' ({action}): OSStatus {err}")

    def _install_monitors(self) -> None:
        if self._global_mon is not None:
            return
        mask = AppKit.NSEventMaskKeyDown | AppKit.NSEventMaskFlagsChanged

        def _handle_event(event) -> None:
            try:
                etype = event.type()
                if etype == AppKit.NSEventTypeKeyDown and self._escape_cancel:
                    if int(event.keyCode()) == 53 and self.is_speaking():
                        self.on_cancel()
                elif etype == AppKit.NSEventTypeFlagsChanged and self._use_fn_invoke:
                    fn_now = bool(int(event.modifierFlags()) & _FN_FLAG)
                    if fn_now != self._fn_down:
                        self._fn_down = fn_now
                        if self._behavior == "hold":
                            if fn_now:
                                self.on_hold_start()
                            else:
                                self.on_hold_end()
                        elif fn_now:
                            self.on_invoke()
            except Exception:
                pass

        self._global_mon = AppKit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
            mask, _handle_event
        )

        def _local_handler(event):
            try:
                if event.type() == AppKit.NSEventTypeKeyDown and int(event.keyCode()) == 49:
                    mods = int(event.modifierFlags()) & (
                        AppKit.NSEventModifierFlagCommand
                        | AppKit.NSEventModifierFlagOption
                        | AppKit.NSEventModifierFlagControl
                    )
                    if mods == 0:
                        win = event.window()
                        fr = win.firstResponder() if win else None
                        cls_name = type(fr).__name__ if fr else ""
                        if "Text" not in cls_name and "Field" not in cls_name and "WK" not in cls_name:
                            self.on_invoke()
                            return None
            except Exception:
                pass
            _handle_event(event)
            return event

        self._local_mon = AppKit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
            mask, _local_handler
        )

    def reload(self, shortcuts_cfg: dict[str, str]) -> None:
        """Apply updated shortcuts configuration cleanly on the main thread."""
        self._ensure_handler()
        self._clear_carbon_hotkeys()

        self._behavior = str(shortcuts_cfg.get("behavior", "toggle")).strip().lower()
        invoke_spec = str(shortcuts_cfg.get("invoke", "Option + Space")).strip()
        cancel_spec = str(shortcuts_cfg.get("cancel", "Escape")).strip()
        reset_spec = str(shortcuts_cfg.get("reset_listening", "Option + R")).strip()
        hud_spec = str(shortcuts_cfg.get("toggle_hud", "Command + Shift + F")).strip()
        paste_spec = str(shortcuts_cfg.get("paste_last", "Control + Command + V")).strip()

        self._use_fn_invoke = "fn" in invoke_spec.lower()
        self._escape_cancel = cancel_spec.lower() == "escape"

        if not self._use_fn_invoke:
            self._register_one(1, "invoke", invoke_spec)
        if not self._escape_cancel:
            self._register_one(2, "cancel", cancel_spec)
        self._register_one(3, "toggle_hud", hud_spec)
        self._register_one(4, "paste_last", paste_spec)
        self._register_one(5, "reset_listening", reset_spec)

        self._install_monitors()

    def teardown(self) -> None:
        self._clear_carbon_hotkeys()
        if self._global_mon is not None:
            AppKit.NSEvent.removeMonitor_(self._global_mon)
            self._global_mon = None
        if self._local_mon is not None:
            AppKit.NSEvent.removeMonitor_(self._local_mon)
            self._local_mon = None

