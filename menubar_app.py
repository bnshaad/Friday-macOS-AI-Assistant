#!/usr/bin/env python3
"""
Friday Native macOS Desktop App (WKWebView) + Menu Bar + Translucent Floating Pill HUD.
Uses native WebKit, SF Symbols, CoreAnimation, and global Carbon/Cocoa invocation shortcuts.
"""

from __future__ import annotations

import asyncio
import subprocess
import threading
from typing import TYPE_CHECKING, Any

import AppKit
import Foundation
import Quartz
import objc
import rumps

from actions.mac_actions import cancel_active_subprocesses
from shortcuts import GlobalShortcutManager

if TYPE_CHECKING:
    from voxpilot import Friday


STATUS_SF_SYMBOLS = {
    "starting": "waveform",
    "setup": "arrow.down.circle",
    "idle": "waveform",
    "hearing": "waveform.circle.fill",
    "listening": "waveform.circle.fill",
    "thinking": "ellipsis.circle",
    "speaking": "speaker.wave.2.fill",
    "paused": "mic.slash",
}

STATE_LABELS = {
    "starting": "Starting",
    "setup": "Setup needed",
    "idle": "Listening",
    "listening": "Listening",
    "hearing": "Hearing speech",
    "thinking": "Processing",
    "speaking": "Speaking",
    "paused": "Paused",
}

STAGE_SHORT_NAMES = ["Mic", "Text", "Route", "Act", "Done"]


def _cgcolor(r: float, g: float, b: float, a: float = 1.0):
    return AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, b, a).CGColor()


class _HUDActions(AppKit.NSObject):
    """Handles subtle close button on borderless floating capsule."""

    def initWithMenuBar_(self, menubar: "FridayMenuBar"):
        self = objc.super(_HUDActions, self).init()
        if self is None:
            return None
        self._menubar = menubar
        return self

    def onCloseHUD_(self, _sender) -> None:
        self._menubar.hide_hud()


class _DragStripView(AppKit.NSView):
    """Transparent top drag region allowing window dragging without interfering with WKWebView clicks."""

    def mouseDownCanMoveWindow(self) -> bool:
        return True


class _WindowDelegate(AppKit.NSObject):
    """Hides the desktop window on close rather than quitting the background voice service."""

    def initWithWindow_(self, window):
        self = objc.super(_WindowDelegate, self).init()
        if self is None:
            return None
        self._window = window
        return self

    def windowShouldClose_(self, _sender) -> bool:
        if self._window is not None:
            self._window.orderOut_(None)
        return False


class FridayDashboardWindow:
    """Native macOS WKWebView desktop window hosting the Hush-inspired Friday UI."""

    WIDTH = 920
    HEIGHT = 630

    def __init__(self, port: int) -> None:
        self.port = port
        self.window: AppKit.NSWindow | None = None
        self.webview = None
        self._delegate = None
        self._loaded = False

    def _ensure_created(self) -> None:
        if self.window is not None:
            return

        bundle = Foundation.NSBundle.bundleWithPath_("/System/Library/Frameworks/WebKit.framework")
        if bundle is not None:
            bundle.load()
        WKWebView = objc.lookUpClass("WKWebView")
        WKWebViewConfiguration = objc.lookUpClass("WKWebViewConfiguration")

        screen = AppKit.NSScreen.mainScreen()
        sf = screen.visibleFrame() if screen else AppKit.NSMakeRect(0, 0, 1440, 900)
        x = sf.origin.x + (sf.size.width - self.WIDTH) / 2.0
        y = sf.origin.y + (sf.size.height - self.HEIGHT) / 2.0

        style = (
            AppKit.NSWindowStyleMaskTitled
            | AppKit.NSWindowStyleMaskClosable
            | AppKit.NSWindowStyleMaskMiniaturizable
            | AppKit.NSWindowStyleMaskResizable
            | AppKit.NSWindowStyleMaskFullSizeContentView
        )
        win = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            AppKit.NSMakeRect(x, y, self.WIDTH, self.HEIGHT),
            style,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        win.setTitle_("Friday")
        win.setTitleVisibility_(AppKit.NSWindowTitleHidden)
        win.setTitlebarAppearsTransparent_(True)
        win.setMinSize_(AppKit.NSMakeSize(740, 480))
        win.setReleasedWhenClosed_(False)
        win.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameVibrantDark))
        win.setBackgroundColor_(AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.118, 0.102, 0.094, 1.0))

        self._delegate = _WindowDelegate.alloc().initWithWindow_(win)
        win.setDelegate_(self._delegate)

        container = AppKit.NSView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, self.WIDTH, self.HEIGHT))
        container.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        win.setContentView_(container)

        cfg = WKWebViewConfiguration.alloc().init()
        wv = WKWebView.alloc().initWithFrame_configuration_(
            AppKit.NSMakeRect(0, 0, self.WIDTH, self.HEIGHT), cfg
        )
        wv.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        # Keep WebView transparent until page paints so there is zero white flash
        try:
            wv.setValue_forKey_(False, "drawsBackground")
        except Exception:
            pass
        container.addSubview_(wv)

        drag = _DragStripView.alloc().initWithFrame_(AppKit.NSMakeRect(76, self.HEIGHT - 32, self.WIDTH - 76, 32))
        drag.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewMinYMargin)
        container.addSubview_(drag)

        self.window = win
        self.webview = wv

    def load_url(self) -> None:
        self._ensure_created()
        if self.webview is None:
            return
        url = Foundation.NSURL.URLWithString_(f"http://127.0.0.1:{self.port}/dashboard")
        req = Foundation.NSURLRequest.requestWithURL_(url)
        self.webview.loadRequest_(req)
        self._loaded = True

    def show(self) -> None:
        self._ensure_created()
        if not self._loaded:
            self.load_url()
        if self.window is not None:
            AppKit.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
            self.window.makeKeyAndOrderFront_(None)

    def hide(self) -> None:
        if self.window is not None:
            self.window.orderOut_(None)

    def toggle(self) -> None:
        if self.window is not None and self.window.isVisible():
            self.hide()
        else:
            self.show()

    @property
    def is_visible(self) -> bool:
        return bool(self.window is not None and self.window.isVisible())


class AnimatedWaveLayer:
    """5-bar CoreAnimation equalizer reflecting live mic/thinking/speaking cadence."""

    BAR_COUNT = 5

    def __init__(self, parent_layer, frame: Quartz.CGRect) -> None:
        self.container = Quartz.CALayer.layer()
        self.container.setFrame_(frame)
        parent_layer.addSublayer_(self.container)

        self.bars: list[Any] = []
        bar_w = 2.5
        gap = 3.0
        total_w = self.BAR_COUNT * bar_w + (self.BAR_COUNT - 1) * gap
        start_x = (frame.size.width - total_w) / 2.0
        max_h = frame.size.height

        for i in range(self.BAR_COUNT):
            bar = Quartz.CALayer.layer()
            bar.setBounds_(Quartz.CGRectMake(0, 0, bar_w, max_h))
            bar.setPosition_(Quartz.CGPointMake(start_x + i * (bar_w + gap) + bar_w / 2.0, max_h / 2.0))
            bar.setCornerRadius_(bar_w / 2.0)
            bar.setBackgroundColor_(_cgcolor(0.92, 0.94, 0.98, 0.45))
            self.container.addSublayer_(bar)
            self.bars.append(bar)

        self._mode = ""
        self.set_state("idle")

    def set_state(self, state: str) -> None:
        if state == self._mode:
            return
        self._mode = state

        palette = {
            "starting": (_cgcolor(0.75, 0.78, 0.85, 0.40), 0.25, 0.35, 1.4),
            "idle":     (_cgcolor(0.85, 0.89, 0.96, 0.50), 0.22, 0.38, 1.5),
            "listening": (_cgcolor(0.85, 0.89, 0.96, 0.55), 0.25, 0.45, 1.2),
            "hearing":  (_cgcolor(0.98, 0.44, 0.44, 0.95), 0.30, 1.00, 0.36),
            "thinking": (_cgcolor(0.38, 0.76, 0.98, 0.95), 0.28, 0.85, 0.48),
            "speaking": (_cgcolor(0.55, 0.68, 0.99, 0.95), 0.28, 0.95, 0.42),
            "paused":   (_cgcolor(0.95, 0.72, 0.28, 0.45), 0.18, 0.18, 0.0),
        }
        color, lo, hi, dur = palette.get(state, palette["idle"])
        heights = [0.65, 1.0, 0.82, 0.95, 0.60]

        for idx, bar in enumerate(self.bars):
            bar.removeAnimationForKey_("wave")
            bar.setBackgroundColor_(color)
            if dur <= 0:
                bar.setTransform_(Quartz.CATransform3DMakeScale(1.0, lo, 1.0))
                continue

            anim = Quartz.CABasicAnimation.animationWithKeyPath_("transform.scale.y")
            anim.setFromValue_(lo * heights[idx])
            anim.setToValue_(hi * heights[idx])
            anim.setDuration_(dur + idx * 0.05)
            anim.setAutoreverses_(True)
            anim.setRepeatCount_(1e9)
            anim.setBeginTime_(Quartz.CACurrentMediaTime() + idx * 0.09)
            timing = Quartz.CAMediaTimingFunction.functionWithName_(Quartz.kCAMediaTimingFunctionEaseInEaseOut)
            anim.setTimingFunction_(timing)
            bar.addAnimation_forKey_(anim, "wave")


class AnimatedRoadmapTrack:
    """5-node horizontal CoreAnimation pipeline track with halo pulse and animated fills."""

    def __init__(self, parent_view: AppKit.NSView, y_bottom: float, width: float) -> None:
        self.layer = Quartz.CALayer.layer()
        self.layer.setFrame_(Quartz.CGRectMake(18, y_bottom, width - 36, 28))
        parent_view.layer().addSublayer_(self.layer)

        inner_w = width - 36
        pad_x = 12.0
        span = (inner_w - pad_x * 2) / 4.0

        self.connectors: list[Any] = []
        self.nodes: list[Any] = []
        self.halo = Quartz.CALayer.layer()
        self.halo.setBounds_(Quartz.CGRectMake(0, 0, 18, 18))
        self.halo.setCornerRadius_(9.0)
        self.halo.setBackgroundColor_(_cgcolor(0.38, 0.76, 0.98, 0.28))
        self.halo.setHidden_(True)
        self.layer.addSublayer_(self.halo)

        halo_scale = Quartz.CABasicAnimation.animationWithKeyPath_("transform.scale")
        halo_scale.setFromValue_(0.75)
        halo_scale.setToValue_(1.45)
        halo_scale.setDuration_(0.85)
        halo_scale.setAutoreverses_(True)
        halo_scale.setRepeatCount_(1e9)
        self.halo.addAnimation_forKey_(halo_scale, "pulse")

        dot_y = 19.0
        for i in range(4):
            x0 = pad_x + i * span
            bg = Quartz.CALayer.layer()
            bg.setFrame_(Quartz.CGRectMake(x0, dot_y - 0.75, span, 1.5))
            bg.setBackgroundColor_(_cgcolor(1.0, 1.0, 1.0, 0.12))
            self.layer.addSublayer_(bg)

            fill = Quartz.CALayer.layer()
            fill.setFrame_(Quartz.CGRectMake(x0, dot_y - 0.75, span, 1.5))
            fill.setBackgroundColor_(_cgcolor(0.32, 0.85, 0.62, 0.75))
            fill.setOpacity_(0.0)
            self.layer.addSublayer_(fill)
            self.connectors.append(fill)

        for i in range(5):
            cx = pad_x + i * span
            dot = Quartz.CALayer.layer()
            dot.setBounds_(Quartz.CGRectMake(0, 0, 7.0, 7.0))
            dot.setPosition_(Quartz.CGPointMake(cx, dot_y))
            dot.setCornerRadius_(3.5)
            dot.setBackgroundColor_(_cgcolor(1.0, 1.0, 1.0, 0.22))
            self.layer.addSublayer_(dot)
            self.nodes.append(dot)

            lbl = AppKit.NSTextField.labelWithString_(STAGE_SHORT_NAMES[i])
            lbl.setFrame_(AppKit.NSMakeRect(18 + cx - 18, y_bottom - 2, 36, 13))
            lbl.setAlignment_(AppKit.NSTextAlignmentCenter)
            lbl.setFont_(AppKit.NSFont.systemFontOfSize_weight_(9.5, AppKit.NSFontWeightMedium))
            lbl.setTextColor_(AppKit.NSColor.colorWithWhite_alpha_(0.75, 0.65))
            parent_view.addSubview_(lbl)

    def update(self, stages: list[dict[str, Any]]) -> None:
        colors = {
            "pending": _cgcolor(1.0, 1.0, 1.0, 0.20),
            "active":  _cgcolor(0.38, 0.76, 0.98, 1.0),
            "done":    _cgcolor(0.30, 0.84, 0.60, 0.95),
            "skipped": _cgcolor(1.0, 1.0, 1.0, 0.12),
            "error":   _cgcolor(0.97, 0.42, 0.42, 0.95),
        }
        active_pos = None
        for i, st in enumerate(stages[:5]):
            status = st.get("status", "pending")
            self.nodes[i].setBackgroundColor_(colors.get(status, colors["pending"]))
            scale = 1.25 if status == "active" else 1.0
            self.nodes[i].setTransform_(Quartz.CATransform3DMakeScale(scale, scale, 1.0))
            if status == "active":
                active_pos = self.nodes[i].position()

        for i in range(4):
            prev_status = stages[i].get("status", "pending") if i < len(stages) else "pending"
            lit = 1.0 if prev_status in ("done", "skipped") else 0.0
            self.connectors[i].setOpacity_(lit)

        if active_pos is not None:
            self.halo.setPosition_(active_pos)
            self.halo.setHidden_(False)
        else:
            self.halo.setHidden_(True)


class LiveRoadmapHUD:
    """Minimal borderless Apple-native floating pill showing live VoxPilot state and 5-step track."""

    WIDTH = 340
    IDLE_HEIGHT = 96
    SPEAK_HEIGHT = 122
    HEADER_HEIGHT = 68

    def __init__(self, menubar: "VoxPilotMenuBar") -> None:
        self.menubar = menubar
        self.panel: AppKit.NSPanel | None = None
        self.fx: AppKit.NSVisualEffectView | None = None
        self.header_view: AppKit.NSView | None = None
        self.actions = _HUDActions.alloc().initWithMenuBar_(menubar)
        self.wave: AnimatedWaveLayer | None = None
        self.track: AnimatedRoadmapTrack | None = None
        self.primary_lbl: AppKit.NSTextField | None = None
        self.timing_lbl: AppKit.NSTextField | None = None
        self.sub_lbl: AppKit.NSTextField | None = None
        self.visible = False
        self._current_height = float(self.IDLE_HEIGHT)
        self._speaking_mode = False
        self._last_subtitle_text = ""

    def _ensure_created(self) -> None:
        if self.panel is not None:
            return

        h = float(self.IDLE_HEIGHT)
        screen = AppKit.NSScreen.mainScreen()
        sf = screen.visibleFrame() if screen else AppKit.NSMakeRect(0, 0, 1440, 900)
        x = sf.origin.x + (sf.size.width - self.WIDTH) / 2.0
        y = sf.origin.y + sf.size.height - h - 10

        style = (
            AppKit.NSWindowStyleMaskBorderless
            | AppKit.NSWindowStyleMaskNonactivatingPanel
        )
        panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            AppKit.NSMakeRect(x, y, self.WIDTH, h),
            style,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        panel.setLevel_(AppKit.NSFloatingWindowLevel)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        panel.setHasShadow_(True)
        panel.setFloatingPanel_(True)
        panel.setHidesOnDeactivate_(False)
        panel.setMovableByWindowBackground_(True)
        panel.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        panel.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameVibrantDark))

        fx = AppKit.NSVisualEffectView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, self.WIDTH, h))
        fx.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        fx.setMaterial_(AppKit.NSVisualEffectMaterialHUDWindow)
        fx.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
        fx.setState_(AppKit.NSVisualEffectStateActive)
        fx.setWantsLayer_(True)
        fx.layer().setCornerRadius_(18.0)
        fx.layer().setMasksToBounds_(True)
        fx.layer().setBorderWidth_(1.0)
        fx.layer().setBorderColor_(_cgcolor(1.0, 1.0, 1.0, 0.14))
        panel.setContentView_(fx)
        self.fx = fx

        # Top-anchored container keeps the header row and 5-step track pinned while the subtitle area expands downward.
        header = AppKit.NSView.alloc().initWithFrame_(
            AppKit.NSMakeRect(0, h - self.HEADER_HEIGHT, self.WIDTH, self.HEADER_HEIGHT)
        )
        header.setAutoresizingMask_(AppKit.NSViewMinYMargin)
        header.setWantsLayer_(True)
        fx.addSubview_(header)
        self.header_view = header

        self.wave = AnimatedWaveLayer(header.layer(), Quartz.CGRectMake(14, 34, 28, 22))

        self.primary_lbl = AppKit.NSTextField.labelWithString_("Listening")
        self.primary_lbl.setFrame_(AppKit.NSMakeRect(48, 35, self.WIDTH - 130, 20))
        self.primary_lbl.setFont_(AppKit.NSFont.systemFontOfSize_weight_(13.0, AppKit.NSFontWeightSemibold))
        self.primary_lbl.setTextColor_(AppKit.NSColor.colorWithWhite_alpha_(0.98, 0.95))
        self.primary_lbl.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
        header.addSubview_(self.primary_lbl)

        self.timing_lbl = AppKit.NSTextField.labelWithString_("")
        self.timing_lbl.setFrame_(AppKit.NSMakeRect(self.WIDTH - 80, 37, 52, 16))
        self.timing_lbl.setAlignment_(AppKit.NSTextAlignmentRight)
        self.timing_lbl.setFont_(AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(10.5, AppKit.NSFontWeightMedium))
        self.timing_lbl.setTextColor_(AppKit.NSColor.colorWithWhite_alpha_(0.78, 0.65))
        header.addSubview_(self.timing_lbl)

        close_btn = AppKit.NSButton.alloc().initWithFrame_(AppKit.NSMakeRect(self.WIDTH - 26, 37, 18, 18))
        close_btn.setBordered_(False)
        close_btn.setTarget_(self.actions)
        close_btn.setAction_("onCloseHUD:")
        xmark = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_("xmark", "Hide HUD")
        if xmark:
            xmark.setTemplate_(True)
            close_btn.setImage_(xmark)
            close_btn.setContentTintColor_(AppKit.NSColor.colorWithWhite_alpha_(0.8, 0.45))
        else:
            close_btn.setTitle_("×")
        header.addSubview_(close_btn)

        self.track = AnimatedRoadmapTrack(header, y_bottom=2, width=self.WIDTH)

        self.sub_lbl = AppKit.NSTextField.wrappingLabelWithString_("Hands-free ready")
        self.sub_lbl.setFrame_(AppKit.NSMakeRect(16, 7, self.WIDTH - 32, h - self.HEADER_HEIGHT - 7))
        self.sub_lbl.setFont_(AppKit.NSFont.systemFontOfSize_(11.0))
        self.sub_lbl.setTextColor_(AppKit.NSColor.colorWithWhite_alpha_(0.82, 0.68))
        self.sub_lbl.setMaximumNumberOfLines_(1)
        self.sub_lbl.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        self.sub_lbl.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        if self.sub_lbl.cell() and hasattr(self.sub_lbl.cell(), "setTruncatesLastVisibleLine_"):
            self.sub_lbl.cell().setTruncatesLastVisibleLine_(True)
        fx.addSubview_(self.sub_lbl)

        self.panel = panel
        self._current_height = h

    def _set_hud_height(self, target_h: float, animate: bool = True) -> None:
        if self.panel is None or abs(self._current_height - target_h) < 0.5:
            return
        self._current_height = float(target_h)
        cur = self.panel.frame()
        top_y = cur.origin.y + cur.size.height
        new_frame = AppKit.NSMakeRect(cur.origin.x, top_y - target_h, cur.size.width, target_h)
        if animate:
            AppKit.NSAnimationContext.beginGrouping()
            AppKit.NSAnimationContext.currentContext().setDuration_(0.20)
            self.panel.animator().setFrame_display_(new_frame, True)
            AppKit.NSAnimationContext.endGrouping()
        else:
            self.panel.setFrame_display_(new_frame, True)

    def show(self, snap: dict[str, Any]) -> None:
        self._ensure_created()
        self.visible = True
        self.update(snap)
        if self.panel:
            self.panel.setAlphaValue_(0.0)
            self.panel.orderFrontRegardless()
            AppKit.NSAnimationContext.beginGrouping()
            AppKit.NSAnimationContext.currentContext().setDuration_(0.18)
            self.panel.animator().setAlphaValue_(1.0)
            AppKit.NSAnimationContext.endGrouping()

    def hide(self) -> None:
        self.visible = False
        if self.panel:
            self.panel.orderOut_(None)

    def update(self, snap: dict[str, Any]) -> None:
        if not self.visible or self.panel is None:
            return
        state = snap.get("overall_state", "idle")
        if self.wave:
            self.wave.set_state(state)

        utt = (snap.get("utterance") or "").strip()
        if state in ("idle", "starting", "paused") and not utt:
            primary = STATE_LABELS.get(state, "Listening")
        elif state == "hearing":
            primary = "Listening..."
        else:
            primary = utt or STATE_LABELS.get(state, "Listening")

        if self.primary_lbl:
            self.primary_lbl.setStringValue_(primary)

        total = snap.get("total_ms")
        if self.timing_lbl:
            self.timing_lbl.setStringValue_(f"{total:.0f} ms" if total is not None else "")

        stages = snap.get("stages", [])
        if self.track:
            self.track.update(stages)

        subtitle = (snap.get("subtitle") or "").strip()
        preview = (snap.get("stream_preview") or snap.get("output") or "").replace("\n", " ").strip()
        active_stage = next((s for s in stages if s.get("status") == "active"), None)
        speaking_mode = state == "speaking"

        if speaking_mode:
            sub = subtitle or (preview if not snap.get("tts_enabled", True) else "Preparing speech...")
        elif state == "paused":
            sub = "Microphone paused"
        elif state == "hearing":
            sub = "Pause briefly to run"
        elif active_stage and active_stage.get("id") != "listen":
            sub = str(active_stage.get("detail") or "")
        elif preview:
            sub = preview
        else:
            sub = subtitle or ("Local-Only Ready" if snap.get("local_only") else "Hands-free ready")
        if snap.get("provider_mode") == "cloud" and not sub.startswith("Cloud AI"):
            sub = f"Cloud AI · {sub}"

        self._set_hud_height(self.SPEAK_HEIGHT if speaking_mode else self.IDLE_HEIGHT, animate=True)

        if speaking_mode != self._speaking_mode and self.fx:
            self._speaking_mode = speaking_mode
            border = _cgcolor(0.38, 0.76, 0.98, 0.34) if speaking_mode else _cgcolor(1.0, 1.0, 1.0, 0.14)
            self.fx.layer().setBorderColor_(border)

        if self.sub_lbl:
            if speaking_mode:
                self.sub_lbl.setFont_(AppKit.NSFont.systemFontOfSize_weight_(12.0, AppKit.NSFontWeightMedium))
                self.sub_lbl.setTextColor_(AppKit.NSColor.colorWithWhite_alpha_(0.99, 0.96))
                self.sub_lbl.setMaximumNumberOfLines_(2)
                display_text = sub
            else:
                self.sub_lbl.setFont_(AppKit.NSFont.systemFontOfSize_(11.0))
                self.sub_lbl.setTextColor_(AppKit.NSColor.colorWithWhite_alpha_(0.82, 0.68))
                self.sub_lbl.setMaximumNumberOfLines_(1)
                display_text = sub[:90]

            if display_text != self._last_subtitle_text:
                self._last_subtitle_text = display_text
                if speaking_mode:
                    self.sub_lbl.setAlphaValue_(0.35)
                    self.sub_lbl.setStringValue_(display_text)
                    AppKit.NSAnimationContext.beginGrouping()
                    AppKit.NSAnimationContext.currentContext().setDuration_(0.14)
                    self.sub_lbl.animator().setAlphaValue_(1.0)
                    AppKit.NSAnimationContext.endGrouping()
                else:
                    self.sub_lbl.setAlphaValue_(1.0)
                    self.sub_lbl.setStringValue_(display_text)


class FridayMenuBar(rumps.App):
    """Native macOS desktop window, menu bar controller, global hotkeys, and floating HUD."""

    def __init__(self, pilot: Friday, open_window_on_start: bool = True) -> None:
        super().__init__("Friday", title="", quit_button=None)
        self.pilot = pilot
        self._open_window_on_start = open_window_on_start
        self._window_opened_once = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending_state = "idle"
        self._pending_detail = ""
        self._dirty = False
        self._quit_signal = False
        self._reload_shortcuts_flag = False
        self._pending_sys_action: str | None = None
        self._bg_error: str | None = None
        self._last_tracker_version = -1
        self._current_symbol = ""

        # Show regular Dock icon + native Cmd+Tab / Reopen behavior for Friday.app
        try:
            AppKit.NSApplication.sharedApplication().setActivationPolicy_(
                AppKit.NSApplicationActivationPolicyRegular
            )
        except Exception:
            pass

        self.window_ctl = FridayDashboardWindow(port=pilot.webhook_port)
        self.hud = LiveRoadmapHUD(self)

        self.shortcuts = GlobalShortcutManager(
            on_invoke=self._hotkey_invoke,
            on_hold_start=self._hotkey_hold_start,
            on_hold_end=self._hotkey_hold_end,
            on_cancel=self._hotkey_cancel,
            on_toggle_hud=self._hotkey_toggle_hud,
            on_paste_last=self._hotkey_paste_last,
            is_speaking=lambda: self.pilot.tracker.snapshot().get("overall_state") == "speaking",
            on_reset_listening=self._hotkey_reset_listening,
        )

        self.status_item = rumps.MenuItem("State: Starting")
        self.last_input_item = rumps.MenuItem("Last: —")
        self.stage_items = [
            rumps.MenuItem("1. Mic: Starting"),
            rumps.MenuItem("2. Text: —"),
            rumps.MenuItem("3. Route: —"),
            rumps.MenuItem("4. Actions: —"),
            rumps.MenuItem("5. Reply: —"),
        ]
        self.window_item = rumps.MenuItem("Open Friday Window", callback=self.open_window)
        self.hud_item = rumps.MenuItem("Hide Floating Pill", callback=self.toggle_hud)
        self.web_item = rumps.MenuItem(
            f"Open in Browser (:{pilot.webhook_port})",
            callback=self.open_web_dashboard,
        )
        self.tts_item = rumps.MenuItem(
            f"Voice: {'On' if pilot.tts_enabled else 'Off'}",
            callback=self.toggle_tts,
        )
        self.pause_item = rumps.MenuItem("Pause Listening", callback=self.toggle_pause)
        self.reset_listen_item = rumps.MenuItem("Reset Listening (Opt+R)", callback=self.reset_listening)
        self.stop_speech_item = rumps.MenuItem("Stop Speaking", callback=self.stop_speaking)
        self.quit_item = rumps.MenuItem("Quit Friday", callback=self.quit_app)

        self.menu = [
            self.status_item,
            self.last_input_item,
            None,
            *self.stage_items,
            None,
            self.window_item,
            self.hud_item,
            self.web_item,
            None,
            self.tts_item,
            self.pause_item,
            self.reset_listen_item,
            self.stop_speech_item,
            None,
            self.quit_item,
        ]

        self.pilot.on_state_change = self._on_state_change
        self.pilot.on_quit_requested = self._request_quit
        self.pilot.on_shortcuts_changed = lambda _sc: setattr(self, "_reload_shortcuts_flag", True)
        self.pilot.on_system_action = lambda act: setattr(self, "_pending_sys_action", act)

        self._ui_timer = rumps.Timer(self._sync_ui, 0.12)
        self._apply_symbol("idle")
        self.hud.show(self.pilot.tracker.snapshot())

        # Re-open window cleanly whenever user clicks the Friday Dock icon
        try:
            nc = Foundation.NSNotificationCenter.defaultCenter()
            self._activate_obs = nc.addObserverForName_object_queue_usingBlock_(
                AppKit.NSApplicationDidBecomeActiveNotification,
                None,
                None,
                self._on_app_activated,
            )
        except Exception:
            self._activate_obs = None

    def _install_main_menu(self) -> None:
        """Install standard Cocoa App + Edit menu so Cmd+V/C/X/A work inside WKWebView inputs."""
        ns_app = AppKit.NSApplication.sharedApplication()
        main_menu = AppKit.NSMenu.alloc().init()

        app_item = AppKit.NSMenuItem.alloc().init()
        app_item.setTitle_("Friday")
        main_menu.addItem_(app_item)
        app_menu = AppKit.NSMenu.alloc().initWithTitle_("Friday")
        hide_mi = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Close Window", "performClose:", "w")
        hide_mi.setTarget_(None)
        app_menu.addItem_(hide_mi)
        app_menu.addItem_(AppKit.NSMenuItem.separatorItem())
        quit_mi = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Quit Friday", "terminate:", "q")
        quit_mi.setTarget_(None)
        app_menu.addItem_(quit_mi)
        app_item.setSubmenu_(app_menu)

        edit_item = AppKit.NSMenuItem.alloc().init()
        edit_item.setTitle_("Edit")
        main_menu.addItem_(edit_item)
        edit_menu = AppKit.NSMenu.alloc().initWithTitle_("Edit")
        for entry in (
            ("Undo", "undo:", "z"),
            ("Redo", "redo:", "Z"),
            None,
            ("Cut", "cut:", "x"),
            ("Copy", "copy:", "c"),
            ("Paste", "paste:", "v"),
            ("Select All", "selectAll:", "a"),
        ):
            if entry is None:
                edit_menu.addItem_(AppKit.NSMenuItem.separatorItem())
                continue
            title, sel, key = entry
            mi = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, sel, key)
            mi.setTarget_(None)
            edit_menu.addItem_(mi)
        edit_item.setSubmenu_(edit_menu)
        ns_app.setMainMenu_(main_menu)

    def _on_app_activated(self, _note) -> None:
        if self._window_opened_once and not self.window_ctl.is_visible:
            self.window_ctl.show()

    def _apply_symbol(self, state: str) -> None:
        sym = STATUS_SF_SYMBOLS.get(state, "waveform")
        if sym == self._current_symbol:
            return
        img = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(sym, "Friday")
        if img is not None:
            img.setTemplate_(True)
            self._current_symbol = sym
            self._icon_nsimage = img
            self.title = ""
            try:
                self._nsapp.setStatusBarIcon()
            except AttributeError:
                pass
        else:
            self.title = STATE_LABELS.get(state, "Friday")

    def _on_state_change(self, state: str, detail: str = "") -> None:
        self._pending_state = state
        if detail:
            self._pending_detail = detail
        self._dirty = True

    def _request_quit(self) -> None:
        self._quit_signal = True

    def _run_coro(self, coro) -> None:
        if self._loop and not self._loop.is_closed():
            asyncio.run_coroutine_threadsafe(coro, self._loop)

    def _hotkey_invoke(self) -> None:
        behavior = str(self.pilot.shortcuts.get("behavior", "toggle")).lower()
        if behavior == "window":
            self.window_ctl.toggle()
            return
        self.smart_pause()

    def _hotkey_hold_start(self) -> None:
        if self.pilot.paused:
            self.toggle_pause(self.pause_item)
        self.hud.show(self.pilot.tracker.snapshot())
        self._run_coro(self.pilot.tts.play_earcon("listen"))

    def _hotkey_hold_end(self) -> None:
        def _pause_after_tail() -> None:
            if not self.pilot.paused:
                self.pilot.paused = True
                if hasattr(self.pilot.stt, "set_muted"):
                    self.pilot.stt.set_muted(True)
                self.pilot.tracker.set_controls(paused=True)
                self._on_state_change("paused")
        threading.Timer(0.45, _pause_after_tail).start()

    def _hotkey_cancel(self) -> None:
        self.pilot.tts.stop()
        cancel_active_subprocesses()
        if hasattr(self.pilot, "cancel_active_task"):
            self._run_coro(self.pilot.cancel_active_task())

    def _hotkey_reset_listening(self) -> None:
        self.reset_listening(None)

    def _hotkey_toggle_hud(self) -> None:
        self.toggle_hud(self.hud_item)

    def _hotkey_paste_last(self) -> None:
        snap = self.pilot.tracker.snapshot()
        txt = (snap.get("output") or snap.get("stream_preview") or "").strip()
        if txt:
            subprocess.Popen(["pbcopy"], stdin=subprocess.PIPE).communicate(txt.encode())
            self.pilot.tracker.set_subtitle("Copied last reply to clipboard")

    def _sync_ui(self, _: rumps.Timer) -> None:
        if self._quit_signal:
            self.quit_app(None)
            return

        if not self._window_opened_once:
            # Wait briefly until DashboardServer binds HTTP port before loading WebView
            if self.pilot.dashboard._runner is not None:
                self._window_opened_once = True
                self._install_main_menu()
                bound_port = self.pilot.dashboard.port
                self.window_ctl.port = bound_port
                self.web_item.title = f"Open in Browser (:{bound_port})"
                self.shortcuts.reload(self.pilot.shortcuts)
                if self._open_window_on_start:
                    self.window_ctl.show()

        if self._bg_error:
            err = self._bg_error
            self._bg_error = None
            rumps.alert("Friday Failed to Start", err)

        if self._reload_shortcuts_flag:
            self._reload_shortcuts_flag = False
            self.shortcuts.reload(self.pilot.shortcuts)

        if self._pending_sys_action:
            act = self._pending_sys_action
            self._pending_sys_action = None
            if act == "toggle_hud":
                self.toggle_hud(self.hud_item)
            elif act == "show_window":
                self.window_ctl.show()
            elif act == "hide_window":
                self.window_ctl.hide()

        tracker = self.pilot.tracker
        if tracker.version != self._last_tracker_version:
            self._last_tracker_version = tracker.version
            snap = tracker.snapshot()
            self._pending_state = snap["overall_state"]
            if snap["utterance"]:
                self._pending_detail = snap["utterance"]
            self._dirty = True

            for idx, st in enumerate(snap.get("stages", [])[:5]):
                detail = str(st.get("detail", "—"))
                if len(detail) > 38:
                    detail = detail[:35] + "..."
                ms = st.get("ms")
                suffix = f" ({ms:.0f}ms)" if ms is not None else ""
                marker = "●" if st.get("status") == "active" else ("✓" if st.get("status") == "done" else "·")
                self.stage_items[idx].title = f"{marker} {STAGE_SHORT_NAMES[idx]}: {detail}{suffix}"

            self.pause_item.title = "Resume Listening" if snap.get("paused") else "Pause Listening"
            self.tts_item.title = f"Voice: {'On' if snap.get('tts_enabled') else 'Off'}"
            self.hud.update(snap)

        if not self._dirty:
            return
        self._dirty = False
        self._apply_symbol(self._pending_state)
        self.status_item.title = f"State: {STATE_LABELS.get(self._pending_state, self._pending_state.title())}"
        if self._pending_detail:
            d = self._pending_detail
            short = d if len(d) <= 42 else d[:39] + "..."
            self.last_input_item.title = f"Last: {short}"

    def open_window(self, _sender: Any = None) -> None:
        self.window_ctl.show()

    def hide_hud(self) -> None:
        self.hud.hide()
        self.hud_item.title = "Show Floating Pill"

    def toggle_hud(self, _sender: rumps.MenuItem) -> None:
        if self.hud.visible:
            self.hide_hud()
        else:
            self.hud.show(self.pilot.tracker.snapshot())
            self.hud_item.title = "Hide Floating Pill"

    def open_web_dashboard(self, _sender: Any) -> None:
        url = f"http://127.0.0.1:{self.pilot.webhook_port}/dashboard"
        subprocess.Popen(["open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def toggle_tts(self, sender: rumps.MenuItem) -> None:
        self.pilot.tts_enabled = not self.pilot.tts_enabled
        if not self.pilot.tts_enabled:
            self.pilot.tts.stop()
        self.pilot.tracker.set_controls(tts_enabled=self.pilot.tts_enabled)
        sender.title = f"Voice: {'On' if self.pilot.tts_enabled else 'Off'}"

    def smart_pause(self) -> None:
        """Pause AI speech if speaking, pause mic if listening, or resume listening if paused."""
        snap = self.pilot.tracker.snapshot()
        is_speaking = self.pilot.tts.is_playing or snap.get("overall_state") == "speaking"
        if is_speaking:
            self.pilot.tts.stop()
            if hasattr(self.pilot, "cancel_active_task"):
                self._run_coro(self.pilot.cancel_active_task())
            self.pilot.paused = True
            if hasattr(self.pilot.stt, "set_muted"):
                self.pilot.stt.set_muted(True)
            self.pilot.tracker.set_controls(paused=True)
            self.pilot.tracker.set_subtitle("Paused")
            self.pause_item.title = "Resume Listening"
            self._on_state_change("paused", "Paused")
            return
        self.toggle_pause(self.pause_item)
        if not self.pilot.paused:
            self.hud.show(self.pilot.tracker.snapshot())
            self._run_coro(self.pilot.tts.play_earcon("listen"))

    def toggle_pause(self, sender: rumps.MenuItem) -> None:
        self.pilot.paused = not self.pilot.paused
        if self.pilot.paused:
            self.pilot.tts.stop()
            if hasattr(self.pilot, "cancel_active_task"):
                self._run_coro(self.pilot.cancel_active_task())
        if hasattr(self.pilot.stt, "set_muted"):
            self.pilot.stt.set_muted(self.pilot.paused)
        self.pilot.tracker.set_controls(paused=self.pilot.paused)
        if self.pilot.paused:
            sender.title = "Resume Listening"
            self.pilot.tracker.set_subtitle("Paused")
            self._on_state_change("paused")
        else:
            sender.title = "Pause Listening"
            self.pilot.tracker.set_subtitle("")
            self._on_state_change("idle")

    def stop_speaking(self, _: rumps.MenuItem) -> None:
        self.pilot.tts.stop()

    def reset_listening(self, _: Any = None) -> None:
        """Immediately drop buffered unwanted speech, reset VAD, and keep listening fresh."""
        self.pilot.tts.stop()
        if hasattr(self.pilot.stt, "reset_listening"):
            self.pilot.stt.reset_listening()
        self.pilot.paused = False
        self.pause_item.title = "Pause Listening"
        self._run_coro(self.pilot.reset_listening())

    def quit_app(self, _: Any) -> None:
        self._ui_timer.stop()
        self.shortcuts.teardown()
        self.window_ctl.hide()
        self.hud.hide()
        self.pilot.stop()
        rumps.quit_application()

    def _run_background_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self.pilot.run_voice_loop())
        except Exception as exc:
            import logging
            logging.getLogger("friday").error(f"Background loop failed: {exc}", exc_info=True)
            self._bg_error = str(exc)
        finally:
            self._loop.close()

    def start(self) -> None:
        self._ui_timer.start()
        t = threading.Thread(target=self._run_background_loop, daemon=True)
        t.start()
        self.run()


VoxPilotMenuBar = FridayMenuBar
