"""
Live Pipeline Telemetry, Settings & Desktop Dashboard UI for Friday v2.

Provides:
  - PipelineTracker: thread-safe 5-stage live roadmap + subtitle state + recent runs
  - DashboardServer: aiohttp SSE + REST + Hush-inspired native desktop UI
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Awaitable, Callable

from aiohttp import web

logger = logging.getLogger("friday.dashboard")

_STAGE_TEMPLATES = [
    ("listen", "Mic"),
    ("stt", "Text"),
    ("route", "Route"),
    ("actions", "Actions"),
    ("tts", "Reply"),
]


class PipelineTracker:
    """Thread-safe telemetry tracking Friday's live execution roadmap."""

    def __init__(self, history_path: Path | None = None, stt_mode: str = "", model_name: str = "") -> None:
        self._lock = threading.Lock()
        self.version = 0
        self.stt_mode = stt_mode
        self.model_name = model_name
        self.paused = False
        self.tts_enabled = True
        self.local_only = False
        self.provider_mode = "local"
        self.pending_confirmation: dict[str, str] | None = None
        self.active_app = ""
        self.engines_health: dict[str, bool] = {}

        self.overall_state = "starting"  # starting|setup|idle|hearing|thinking|speaking|paused
        self.utterance = ""
        self.source = ""
        self.intent = ""
        self.route_path = ""
        self.engine = ""
        self.stream_preview = ""
        self.spoken_subtitle = ""
        self.output = ""
        self.total_ms: float | None = None
        self.model_status: dict[str, Any] = {}
        self.action_steps: list[dict[str, Any]] = []
        self.stages: list[dict[str, Any]] = self._fresh_stages(idle=True)

        self._run_t0: float | None = None
        self.recent: deque[dict[str, Any]] = deque(maxlen=15)
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[str]]] = set()

        if history_path and history_path.exists():
            self._load_recent(history_path)

    @staticmethod
    def _fresh_stages(idle: bool = False) -> list[dict[str, Any]]:
        stages = []
        for idx, (sid, title) in enumerate(_STAGE_TEMPLATES):
            status = "active" if (idle and idx == 0) else "pending"
            detail = "Waiting for voice..." if (idle and idx == 0) else "—"
            stages.append({"id": sid, "title": title, "status": status, "detail": detail, "ms": None})
        return stages

    def _load_recent(self, path: Path) -> None:
        try:
            lines = path.read_text(errors="replace").splitlines()[-12:]
            for line in lines:
                if not line.strip():
                    continue
                item = json.loads(line)
                self.recent.appendleft({
                    "ts": item.get("timestamp", 0),
                    "input": item.get("input", ""),
                    "intent": item.get("intent", ""),
                    "engine": item.get("engine", ""),
                    "actions": item.get("actions", []),
                    "output": item.get("output", ""),
                    "latency_ms": round(float(item.get("latency_ms", 0)), 1),
                })
        except Exception:
            pass

    def _stage(self, sid: str) -> dict[str, Any]:
        for s in self.stages:
            if s["id"] == sid:
                return s
        return self.stages[0]

    def _notify_locked(self) -> None:
        self.version += 1
        if not self._subscribers:
            return
        payload = json.dumps(self._build_snapshot_locked())
        dead: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[str]]] = []
        for loop, q in list(self._subscribers):
            if loop.is_closed():
                dead.append((loop, q))
                continue
            try:
                loop.call_soon_threadsafe(self._push_queue, q, payload)
            except Exception:
                dead.append((loop, q))
        for item in dead:
            self._subscribers.discard(item)

    @staticmethod
    def _push_queue(q: asyncio.Queue[str], payload: str) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            pass

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[str]:
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=32)
        with self._lock:
            self._subscribers.add((loop, q))
        return q

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue[str]) -> None:
        with self._lock:
            self._subscribers.discard((loop, q))

    def set_health(self, report: dict[str, bool]) -> None:
        with self._lock:
            self.engines_health = dict(report)
            self._notify_locked()

    def set_controls(
        self,
        paused: bool | None = None,
        tts_enabled: bool | None = None,
        local_only: bool | None = None,
    ) -> None:
        with self._lock:
            if paused is not None:
                self.paused = paused
                if paused:
                    self.overall_state = "paused"
                    s = self._stage("listen")
                    s["status"] = "pending"
                    s["detail"] = "Mic paused"
                elif self.overall_state == "paused":
                    self.overall_state = "idle"
                    s = self._stage("listen")
                    s["status"] = "active"
                    s["detail"] = "Listening..." if self.stt_mode == "direct_mic" else "Waiting for Fn"
            if tts_enabled is not None:
                self.tts_enabled = tts_enabled
            if local_only is not None:
                self.local_only = bool(local_only)
            self._notify_locked()

    def set_provider(self, mode: str, engine: str = "") -> None:
        with self._lock:
            self.provider_mode = mode if mode in ("local", "cloud", "blocked") else "local"
            if engine:
                self.engine = engine
            self._notify_locked()

    def set_pending_confirmation(self, pending: dict[str, str] | None) -> None:
        with self._lock:
            self.pending_confirmation = dict(pending) if pending else None
            self._notify_locked()

    def set_setup_needed(self) -> None:
        with self._lock:
            self.overall_state = "setup"
            self._stage("listen").update({"status": "active", "detail": "Download voice models (~640 MB)"})
            self._notify_locked()

    def set_model_status(self, model_status: dict[str, Any]) -> None:
        with self._lock:
            self.model_status = dict(model_status)
            self._notify_locked()

    def set_listening_ready(self) -> None:
        with self._lock:
            if not self.paused:
                self.overall_state = "idle"
                s = self._stage("listen")
                s["status"] = "active"
                s["detail"] = "Hands-free (pause ~0.45s)" if self.stt_mode == "direct_mic" else "Hold Fn via Hush"
            self._notify_locked()

    def on_vad_state(self, speaking: bool) -> None:
        with self._lock:
            if self.paused:
                return
            if speaking:
                self.overall_state = "hearing"
                self.stages = self._fresh_stages(idle=False)
                self.utterance = ""
                self.intent = ""
                self.route_path = ""
                self.engine = ""
                self.stream_preview = ""
                self.spoken_subtitle = ""
                self.output = ""
                self.total_ms = None
                self.action_steps = []
                self._stage("listen").update({"status": "active", "detail": "Speech detected — keep talking...", "ms": None})
            else:
                if self.overall_state == "hearing":
                    self.overall_state = "thinking"
                    self._stage("listen").update({"status": "done", "detail": "Pause detected"})
                    self._stage("stt").update({"status": "active", "detail": "Decoding Parakeet ONNX..."})
            self._notify_locked()

    def start_command(self, text: str, source: str, active_app: str = "", stt_ms: float | None = None) -> None:
        with self._lock:
            self._run_t0 = time.monotonic()
            self.overall_state = "thinking"
            self.utterance = text
            self.source = source
            self.active_app = active_app
            self.intent = ""
            self.route_path = ""
            self.engine = ""
            self.stream_preview = ""
            self.spoken_subtitle = ""
            self.output = ""
            self.total_ms = None
            self.action_steps = []

            self.stages = self._fresh_stages(idle=False)
            self._stage("listen").update({
                "status": "done",
                "detail": "Pause endpointed" if source == "direct-mic" else f"Source: {source}",
            })
            self._stage("stt").update({
                "status": "done",
                "detail": f'"{text[:65]}"',
                "ms": round(stt_ms, 1) if stt_ms is not None else None,
            })
            self._stage("route").update({"status": "active", "detail": "Matching / classifying..."})
            self._notify_locked()

    def set_routing(self, path: str, intent: str, engine: str, route_ms: float | None = None, active: bool = False) -> None:
        with self._lock:
            self.route_path = path
            self.intent = intent
            self.engine = engine
            low = (engine or "").lower()
            if low == "gemini":
                self.provider_mode = "cloud"
            elif low == "blocked":
                self.provider_mode = "blocked"
            else:
                self.provider_mode = "local"
            detail = f"{path} → {engine}" + (f" ({intent})" if intent else "")
            self._stage("route").update({
                "status": "active" if active else "done",
                "detail": detail,
                "ms": round(route_ms, 1) if route_ms is not None else None,
            })
            self._notify_locked()

    def append_stream_token(self, token: str) -> None:
        with self._lock:
            self.stream_preview = (self.stream_preview + token)[-400:]
            self._stage("actions").update({"status": "skipped", "detail": "Direct Q&A (no OS actions)"})
            if not self.spoken_subtitle:
                self._stage("tts").update({"status": "active", "detail": "Streaming speech..."})
            self._notify_locked()

    def set_actions_plan(self, steps: list[dict[str, Any]]) -> None:
        with self._lock:
            self.action_steps = [
                {
                    "action": str(s.get("action", "")),
                    "params": s.get("params", {}),
                    "status": "pending",
                    "result": "",
                }
                for s in steps
            ]
            if self.action_steps:
                names = ", ".join(s["action"] for s in self.action_steps[:4])
                self._stage("actions").update({"status": "active", "detail": f"0/{len(self.action_steps)}: {names}"})
            else:
                self._stage("actions").update({"status": "skipped", "detail": "No OS actions"})
            self._notify_locked()

    def update_action(self, idx: int, status: str, result: str = "") -> None:
        with self._lock:
            if 0 <= idx < len(self.action_steps):
                self.action_steps[idx]["status"] = status
                if result:
                    self.action_steps[idx]["result"] = result[:180]
                done_cnt = sum(1 for s in self.action_steps if s["status"] == "done")
                total_cnt = len(self.action_steps)
                cur = self.action_steps[idx]["action"]
                all_done = all(s["status"] in ("done", "error") for s in self.action_steps)
                any_err = any(s["status"] == "error" for s in self.action_steps)
                self._stage("actions").update({
                    "status": "error" if any_err else ("done" if all_done else "active"),
                    "detail": f"{done_cnt}/{total_cnt} completed ({cur})" if all_done else f"Running {cur} ({idx + 1}/{total_cnt})...",
                })
            self._notify_locked()

    def set_speaking(self, text: str) -> None:
        with self._lock:
            self.overall_state = "speaking"
            short = (text or "").replace("\n", " ")[:75]
            self._stage("tts").update({"status": "active", "detail": f"Speaking: {short}" if short else "Speaking..."})
            self._notify_locked()

    def set_subtitle(self, text: str) -> None:
        clean = re.sub(r"\s+", " ", (text or "")).strip()
        with self._lock:
            if self.spoken_subtitle == clean:
                return
            self.spoken_subtitle = clean
            if clean and self.overall_state == "speaking":
                self._stage("tts").update({"status": "active", "detail": clean[:75]})
            self._notify_locked()

    def finish_run(self, output: str, total_ms: float, actions_used: list[str] | None = None, error: bool = False) -> None:
        with self._lock:
            self.output = output
            self.spoken_subtitle = ""
            self.total_ms = round(total_ms, 1)
            is_cancelled = error and str(output or "").lower().startswith("cancelled")
            if self._stage("route")["status"] == "active":
                self._stage("route").update({
                    "status": "error" if error else "done",
                    "detail": "Cancelled" if is_cancelled else ("Interrupted" if error else self._stage("route")["detail"]),
                })
            if self.action_steps:
                if error:
                    for step in self.action_steps:
                        if step.get("status") in ("pending", "running"):
                            step["status"] = "error"
                            if not step.get("result"):
                                step["result"] = "Cancelled." if is_cancelled else "Aborted."
                    if self._stage("actions")["status"] == "active":
                        self._stage("actions").update({
                            "status": "error",
                            "detail": "Cancelled" if is_cancelled else "Aborted",
                        })
                elif self._stage("actions")["status"] == "active":
                    self._stage("actions")["status"] = "done"
            self._stage("tts").update({
                "status": "error" if error else "done",
                "detail": ((output or "")[:75] or "Error occurred") if error else f"Finished in {total_ms:.0f}ms",
                "ms": round(total_ms, 1),
            })
            self.overall_state = "paused" if self.paused else "idle"
            self._stage("listen").update({
                "status": "pending" if self.paused else "active",
                "detail": "Mic paused" if self.paused else ("Hands-free ready" if self.stt_mode == "direct_mic" else "Hold Fn ready"),
            })
            if self.utterance:
                self.recent.appendleft({
                    "ts": time.time(),
                    "input": self.utterance,
                    "intent": self.intent,
                    "engine": self.engine or self.route_path,
                    "actions": actions_used or [a["action"] for a in self.action_steps],
                    "output": (output or "")[:240],
                    "latency_ms": round(total_ms, 1),
                })
            self._notify_locked()

    def reset_listening_state(self, note: str = "Listening reset — ready") -> None:
        """Clear partial speech/stages after discarding unwanted audio and stay active."""
        with self._lock:
            self.paused = False
            self.overall_state = "idle"
            self.utterance = ""
            self.source = ""
            self.intent = ""
            self.route_path = ""
            self.engine = ""
            self.stream_preview = ""
            self.spoken_subtitle = note
            self.output = ""
            self.total_ms = None
            self.action_steps = []
            self.stages = self._fresh_stages(idle=True)
            self._stage("listen").update({
                "status": "active",
                "detail": "Hands-free ready" if self.stt_mode == "direct_mic" else "Hold Fn ready",
                "ms": None,
            })
            self._notify_locked()

    def _build_snapshot_locked(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "overall_state": self.overall_state,
            "stt_mode": self.stt_mode,
            "model_name": self.model_name,
            "paused": self.paused,
            "tts_enabled": self.tts_enabled,
            "local_only": self.local_only,
            "provider_mode": self.provider_mode,
            "pending_confirmation": self.pending_confirmation,
            "active_app": self.active_app,
            "engines_health": self.engines_health,
            "utterance": self.utterance,
            "source": self.source,
            "intent": self.intent,
            "route_path": self.route_path,
            "engine": self.engine,
            "stream_preview": self.stream_preview,
            "subtitle": self.spoken_subtitle,
            "output": self.output,
            "total_ms": self.total_ms,
            "model_status": self.model_status,
            "action_steps": list(self.action_steps),
            "stages": [dict(s) for s in self.stages],
            "recent": list(self.recent),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._build_snapshot_locked()


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Friday</title>
<style>
  :root {
    --sidebar: #171412;
    --bg: #1E1A18;
    --card: #26211F;
    --card-hover: #2C2724;
    --input-bg: #1B1715;
    --border: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.14);
    --text: #F4EFEA;
    --sub: #ABA29B;
    --muted: #766D67;
    --coral: #E67761;
    --coral-bg: rgba(230, 119, 97, 0.14);
    --accent: #38BDF8;
    --ok: #34D399;
    --warn: #F59E0B;
    --err: #F87171;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; overflow: hidden; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif;
    font-size: 13px;
    -webkit-font-smoothing: antialiased;
    user-select: none;
  }

  .app-shell { display: flex; height: 100vh; width: 100vw; }

  .sidebar {
    width: 214px;
    min-width: 214px;
    background: var(--sidebar);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    padding: 36px 12px 12px;
  }

  .brand-wrap { padding: 4px 6px 18px; }
  .keycap-badge {
    display: inline-flex;
    align-items: center;
    gap: 2px;
    padding: 5px 7px;
    border-radius: 10px;
    background: linear-gradient(180deg, #F0EAE1 0%, #DCD3C6 100%);
    box-shadow: 0 2px 6px rgba(0,0,0,0.45), inset 0 -2px 0 rgba(0,0,0,0.16);
    border: 1px solid rgba(255,255,255,0.6);
  }
  .kcap {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 22px;
    height: 22px;
    border-radius: 5px;
    font-family: "SF Pro Rounded", -apple-system, sans-serif;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: -0.02em;
    background: #27221F;
    color: #F4EFEA;
    box-shadow: inset 0 -2px 0 rgba(0,0,0,0.45), 0 1px 1px rgba(0,0,0,0.3);
  }
  .kcap.lead { background: #89251F; color: #FFF4F1; }

  .nav { display: flex; flex-direction: column; gap: 3px; flex: 1; }
  .nav-btn {
    width: 100%;
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 10px;
    border-radius: 8px;
    background: transparent;
    border: none;
    color: var(--sub);
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    text-align: left;
    transition: background 0.14s, color 0.14s;
  }
  .nav-btn svg { width: 15px; height: 15px; flex-shrink: 0; stroke: currentColor; fill: none; stroke-width: 1.7; opacity: 0.85; }
  .nav-btn:hover { background: rgba(255,255,255,0.04); color: var(--text); }
  .nav-btn.active { background: var(--coral-bg); color: var(--coral); }
  .nav-btn.active svg { opacity: 1; }

  .sidebar-footer {
    border-top: 1px solid var(--border);
    padding: 11px 6px 2px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 11px;
    color: var(--muted);
  }
  .footer-model {
    display: flex;
    align-items: center;
    gap: 7px;
    overflow: hidden;
    white-space: nowrap;
    text-overflow: ellipsis;
    cursor: pointer;
    color: var(--sub);
  }
  .footer-model:hover { color: var(--text); }
  .status-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; background: var(--ok); transition: background 0.2s, box-shadow 0.2s; }
  .status-dot.hearing { background: var(--coral); box-shadow: 0 0 8px var(--coral); }
  .status-dot.thinking { background: var(--accent); box-shadow: 0 0 8px var(--accent); }
  .status-dot.speaking { background: #A78BFA; box-shadow: 0 0 8px #A78BFA; }
  .status-dot.paused { background: var(--warn); }

  .main { flex: 1; overflow-y: auto; padding: 28px 32px 24px; }
  .main-inner { max-width: 720px; margin: 0 auto; }

  .page { display: none; }
  .page.active { display: block; opacity: 1; }

  .page-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 18px; }
  .page-title {
    font-family: "New York", "Iowan Old Style", Georgia, serif;
    font-style: italic;
    font-weight: 400;
    font-size: 29px;
    letter-spacing: -0.01em;
    color: #F7F2ED;
  }
  .live-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 5px 11px;
    border-radius: 999px;
    background: var(--card);
    border: 1px solid var(--border);
    font-size: 11.5px;
    color: var(--sub);
    cursor: pointer;
  }
  .live-pill:hover { border-color: var(--border-strong); color: var(--text); }

  .eq { display: inline-flex; gap: 2.5px; align-items: center; height: 14px; }
  .eq span { width: 2.5px; height: 4px; border-radius: 2px; background: var(--muted); transition: height 0.2s, background 0.2s; }
  .eq.idle span { background: var(--ok); height: 6px; animation: pulse 2s ease-in-out infinite; }
  .eq.hearing span { background: var(--coral); animation: eq 0.42s ease-in-out infinite alternate; }
  .eq.thinking span { background: var(--accent); animation: eq 0.52s ease-in-out infinite alternate; }
  .eq.speaking span { background: #A78BFA; animation: eq 0.46s ease-in-out infinite alternate; }
  .eq.paused span { background: var(--warn); height: 4px; }
  .eq span:nth-child(2) { animation-delay: 0.1s; }
  .eq span:nth-child(3) { animation-delay: 0.2s; }
  @keyframes eq { from { height: 4px; } to { height: 14px; } }
  @keyframes pulse { 0%,100% { opacity: 0.55; } 50% { opacity: 1; } }

  .sec-label {
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--muted);
    margin: 20px 0 8px 2px;
  }
  .sec-label:first-of-type { margin-top: 4px; }

  .group-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }
  .row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 11px 16px;
    border-bottom: 1px solid rgba(255,255,255,0.055);
  }
  .row:last-child { border-bottom: none; }
  .row-left { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
  .row-title { display: flex; align-items: center; gap: 7px; font-size: 13.5px; font-weight: 500; color: var(--text); }
  .row-desc { font-size: 11.5px; color: var(--muted); }
  .info-dot {
    display: inline-flex; align-items: center; justify-content: center;
    width: 14px; height: 14px; border-radius: 50%;
    border: 1px solid var(--border-strong); color: var(--muted);
    font-size: 9.5px; font-style: normal; cursor: help;
  }
  .row-right { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }

  select.pill-sel, button.pill-btn {
    appearance: none;
    background: var(--input-bg);
    color: var(--text);
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    outline: none;
    transition: border-color 0.14s, background 0.14s;
  }
  select.pill-sel {
    padding-right: 26px;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='6' viewBox='0 0 10 6'%3E%3Cpath d='M1 1l4 4 4-4' stroke='%23ABA29B' stroke-width='1.5' fill='none' stroke-linecap='round'/%3E%3C/svg%3E");
    background-repeat: no-repeat;
    background-position: right 9px center;
  }
  select.pill-sel:hover, button.pill-btn:hover { border-color: rgba(255,255,255,0.28); background: #2D2724; }
  button.pill-btn.active { border-color: var(--coral); color: var(--coral); background: var(--coral-bg); }
  .reset-btn {
    width: 26px; height: 26px; display: inline-flex; align-items: center; justify-content: center;
    border-radius: 7px; background: transparent; border: none; color: var(--muted); cursor: pointer;
  }
  .reset-btn:hover { color: var(--text); background: rgba(255,255,255,0.06); }
  .reset-btn svg { width: 13px; height: 13px; stroke: currentColor; fill: none; stroke-width: 1.8; }

  .keycap-pill {
    background: var(--input-bg);
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    padding: 5px 11px;
    font-size: 12px;
    font-weight: 500;
    color: var(--text);
    font-family: "SF Mono", ui-monospace, monospace;
  }

  .model-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 14px;
  }
  .model-box-head { font-size: 14px; font-weight: 600; color: var(--text); margin-bottom: 3px; }
  .model-box-sub { font-size: 12px; color: var(--muted); margin-bottom: 14px; }
  .model-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .mcard {
    background: #1F1B19;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .mcard:hover { border-color: var(--border-strong); background: #241F1D; }
  .mcard.selected { border-color: var(--coral); background: rgba(230, 119, 97, 0.08); }
  .mcard-top { display: flex; justify-content: space-between; align-items: center; font-size: 13px; font-weight: 600; color: var(--text); }
  .mcard-name { font-size: 11.5px; color: var(--coral); font-weight: 500; }
  .mcard-desc { font-size: 11.5px; color: var(--sub); line-height: 1.4; }
  .badge-mini {
    font-size: 10px; font-weight: 600; padding: 2px 7px; border-radius: 999px;
    background: rgba(255,255,255,0.06); color: var(--sub);
  }
  .badge-mini.ok { background: rgba(52, 211, 153, 0.14); color: var(--ok); }
  .badge-mini.warn { background: rgba(248, 113, 113, 0.14); color: var(--err); }

  .rail-wrap { position: relative; padding: 14px 8px 6px; }
  .rail-bg { position: absolute; top: 21px; left: 9%; right: 9%; height: 2px; background: rgba(255,255,255,0.1); }
  .rail-fill { position: absolute; top: 21px; left: 9%; height: 2px; width: 0%; background: linear-gradient(90deg, var(--ok), var(--coral)); transition: width 0.25s; }
  .nodes { position: relative; display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; z-index: 1; }
  .n { display: flex; flex-direction: column; align-items: center; text-align: center; gap: 6px; }
  .ndot { width: 12px; height: 12px; border-radius: 50%; background: #312B28; border: 2px solid var(--card); transition: transform 0.22s, background 0.22s; }
  .n.active .ndot { background: var(--coral); transform: scale(1.25); box-shadow: 0 0 0 5px rgba(230,119,97,0.18); }
  .n.done .ndot { background: var(--ok); }
  .n.error .ndot { background: var(--err); }
  .n.skipped .ndot { opacity: 0.35; }
  .ntitle { font-size: 11px; font-weight: 600; color: var(--sub); }
  .ndetail { font-size: 11px; color: var(--muted); max-width: 118px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  .utt { font-size: 15px; font-weight: 500; color: var(--text); margin-bottom: 6px; user-select: text; }
  .out { font-size: 13px; line-height: 1.55; color: var(--sub); white-space: pre-wrap; min-height: 24px; user-select: text; transition: color 0.15s; }
  .out.speaking { color: var(--text); font-weight: 500; }

  .cmd-form { display: flex; gap: 8px; margin-top: 14px; }
  input.txt-inp {
    flex: 1; background: var(--input-bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; font-size: 13px; outline: none;
    user-select: text; -webkit-user-select: text;
  }
  input.txt-inp:focus { border-color: var(--coral); }

  .hist-item {
    display: flex; justify-content: space-between; align-items: flex-start; gap: 14px;
    padding: 11px 15px; border-bottom: 1px solid rgba(255,255,255,0.05);
  }
  .hist-item:last-child { border-bottom: none; }
  .hist-q { font-size: 13px; font-weight: 500; color: var(--text); }
  .hist-a { font-size: 12px; color: var(--sub); margin-top: 3px; user-select: text; }
  .ms { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; white-space: nowrap; }

  .setup-card {
    background: linear-gradient(135deg, rgba(230, 119, 97, 0.12), rgba(38, 33, 31, 0.96));
    border: 1px solid rgba(230, 119, 97, 0.32);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 18px;
  }
  .setup-head { font-size: 13.5px; font-weight: 600; color: var(--text); margin-bottom: 4px; }
  .setup-sub { font-size: 12px; color: var(--sub); margin-bottom: 10px; line-height: 1.4; }
  .pbar-wrap { width: 100%; height: 6px; border-radius: 99px; background: rgba(255,255,255,0.08); overflow: hidden; margin-bottom: 10px; }
  .pbar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, var(--coral), #F3A683); transition: width 0.2s; }
</style>
</head>
<body>
<div class="app-shell">
  <aside class="sidebar">
    <div class="brand-wrap">
      <div class="keycap-badge" aria-label="Friday">
        <span class="kcap lead">f</span>
        <span class="kcap">r</span>
        <span class="kcap">i</span>
        <span class="kcap">d</span>
        <span class="kcap">a</span>
        <span class="kcap">y</span>
      </div>
    </div>

    <nav class="nav" id="nav">
      <button class="nav-btn active" data-tab="general" onclick="showTab('general')">
        <svg viewBox="0 0 24 24"><path d="M3 7c3-4 6 4 9 0s6 4 9 0M3 13c3-4 6 4 9 0s6 4 9 0M3 19c3-4 6 4 9 0s6 4 9 0"/></svg>
        General
      </button>
      <button class="nav-btn" data-tab="roadmap" onclick="showTab('roadmap')">
        <svg viewBox="0 0 24 24"><circle cx="5" cy="12" r="2.5"/><circle cx="12" cy="12" r="2.5"/><circle cx="19" cy="12" r="2.5"/><path d="M7.5 12h2M14.5 12h2"/></svg>
        Roadmap
      </button>
      <button class="nav-btn" data-tab="macros" onclick="showTab('macros')">
        <svg viewBox="0 0 24 24"><path d="M4 7h10M4 12h16M4 17h7"/><path d="M18 5l2 2-2 2"/></svg>
        Macros
      </button>
      <button class="nav-btn" data-tab="history" onclick="showTab('history')">
        <svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5M12 7v5l3 2"/></svg>
        History
      </button>
      <button class="nav-btn" data-tab="models" onclick="showTab('models')">
        <svg viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 1v5M15 1v5M9 18v5M15 18v5M1 9h5M1 15h5M18 9h5M18 15h5"/></svg>
        Models
      </button>
      <button class="nav-btn" data-tab="memory" onclick="showTab('memory')">
        <svg viewBox="0 0 24 24"><path d="M12 3a6 6 0 0 0-6 6v4l-2 2v1h16v-1l-2-2V9a6 6 0 0 0-6-6Z"/><path d="M9.5 19a2.5 2.5 0 0 0 5 0"/></svg>
        Memory
      </button>
      <button class="nav-btn" data-tab="about" onclick="showTab('about')">
        <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/></svg>
        About
      </button>
    </nav>

    <div class="sidebar-footer">
      <div class="footer-model" onclick="showTab('models')" title="Switch AI model">
        <span class="status-dot" id="footer-dot"></span>
        <span id="footer-label">Parakeet · Qwen 4B</span>
      </div>
      <span id="footer-ver">v2.0.0</span>
    </div>
  </aside>

  <main class="main">
    <div class="main-inner">

      <section class="page active" id="tab-general">
        <div class="page-header">
          <h1 class="page-title">General</h1>
          <div class="row-right">
            <span class="badge-mini ok" id="provider-badge" title="Current AI inference path">Local AI</span>
            <div class="live-pill" onclick="showTab('roadmap')">
              <div id="eq" class="eq idle"><span></span><span></span><span></span></div>
              <span id="state-text">Listening</span>
            </div>
          </div>
        </div>

        <div id="setup-banner" class="setup-card" style="display:none">
          <div class="setup-head">First-Launch Voice Setup</div>
          <div class="setup-sub" id="setup-text">Download on-device Parakeet STT (~640 MB) &amp; Kokoro Voice (~196 MB) once to enable hands-free speech.</div>
          <div class="pbar-wrap" id="setup-pbar-wrap" style="display:none"><div class="pbar-fill" id="setup-pbar"></div></div>
          <div class="row-right">
            <button class="pill-btn active" id="btn-dl-all" onclick="sysAction('download_models_all')">Download All (~836 MB)</button>
            <button class="pill-btn" id="btn-dl-stt" onclick="sysAction('download_models_stt')">Speech Only (~640 MB)</button>
          </div>
        </div>

        <div class="sec-label">Shortcuts</div>
        <div class="group-card">
          <div class="row">
            <div class="row-left">
              <div class="row-title">Invoke / Smart Pause <span class="info-dot" title="Global shortcut to pause speaking/listening or resume">i</span></div>
              <div class="row-desc">Option + Space works globally; press Space inside Friday to pause speaking or listening.</div>
            </div>
            <div class="row-right">
              <select id="sc-invoke" class="pill-sel" onchange="saveShortcuts()">
                <option value="Option + Space">Option + Space</option>
                <option value="Command + Shift + Space">Command + Shift + Space</option>
                <option value="Control + Space">Control + Space</option>
                <option value="Option + F">Option + F</option>
                <option value="Fn (Globe)">Fn (Globe)</option>
                <option value="Disabled">Disabled</option>
              </select>
              <button class="reset-btn" title="Reset to default" onclick="resetShortcut('invoke','Option + Space')">
                <svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>
              </button>
            </div>
          </div>

          <div class="row">
            <div class="row-left">
              <div class="row-title">Shortcut Behavior <span class="info-dot" title="Choose what pressing the invoke shortcut does">i</span></div>
            </div>
            <div class="row-right">
              <select id="sc-behavior" class="pill-sel" onchange="saveShortcuts()">
                <option value="toggle">Toggle Listening</option>
                <option value="hold">Push to Talk (Hold)</option>
                <option value="window">Toggle Friday Window</option>
              </select>
            </div>
          </div>

          <div class="row">
            <div class="row-left">
              <div class="row-title">Cancel Shortcut <span class="info-dot" title="Interrupt Friday mid-sentence immediately">i</span></div>
            </div>
            <div class="row-right">
              <select id="sc-cancel" class="pill-sel" onchange="saveShortcuts()">
                <option value="Escape">Escape</option>
                <option value="Option + Escape">Option + Escape</option>
              </select>
              <button class="reset-btn" title="Reset" onclick="resetShortcut('cancel','Escape')">
                <svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>
              </button>
            </div>
          </div>

          <div class="row">
            <div class="row-left">
              <div class="row-title">Reset Listening <span class="info-dot" title="Discard unwanted speech heard by the mic and start fresh">i</span></div>
              <div class="row-desc">Clears buffered mic audio or unintended noise without pausing Friday.</div>
            </div>
            <div class="row-right">
              <select id="sc-reset" class="pill-sel" onchange="saveShortcuts()">
                <option value="Option + R">Option + R</option>
                <option value="Control + Option + R">Control + Option + R</option>
                <option value="Command + Shift + R">Command + Shift + R</option>
                <option value="Control + R">Control + R</option>
                <option value="Disabled">Disabled</option>
              </select>
              <button class="reset-btn" title="Reset to default" onclick="resetShortcut('reset_listening','Option + R')">
                <svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>
              </button>
            </div>
          </div>

          <div class="row">
            <div class="row-left">
              <div class="row-title">Floating Pill Shortcut <span class="info-dot" title="Show or hide the compact live subtitle bar">i</span></div>
            </div>
            <div class="row-right">
              <select id="sc-hud" class="pill-sel" onchange="saveShortcuts()">
                <option value="Command + Shift + F">Command + Shift + F</option>
                <option value="Command + Shift + P">Command + Shift + P</option>
                <option value="Disabled">Disabled</option>
              </select>
              <button class="reset-btn" title="Reset" onclick="resetShortcut('toggle_hud','Command + Shift + F')">
                <svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>
              </button>
            </div>
          </div>

          <div class="row">
            <div class="row-left">
              <div class="row-title">Copy Last Reply <span class="info-dot" title="Copy Friday's latest spoken answer to clipboard">i</span></div>
            </div>
            <div class="row-right">
              <select id="sc-paste" class="pill-sel" onchange="saveShortcuts()">
                <option value="Control + Command + V">Ctrl + Command + V</option>
                <option value="Command + Shift + C">Command + Shift + C</option>
                <option value="Disabled">Disabled</option>
              </select>
              <button class="reset-btn" title="Reset" onclick="resetShortcut('paste_last','Control + Command + V')">
                <svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>
              </button>
            </div>
          </div>
        </div>

        <div class="sec-label">Voice &amp; Floating Bar</div>
        <div class="group-card">
          <div class="row">
            <div class="row-left">
              <div class="row-title">Hands-Free Microphone</div>
              <div class="row-desc">Pause ~0.45s after speaking to run commands automatically.</div>
            </div>
            <div class="row-right">
              <button id="btn-pause" class="pill-btn" onclick="ctrl('toggle_pause')">Pause Mic</button>
            </div>
          </div>
          <div class="row">
            <div class="row-left">
              <div class="row-title">Neural Voice Output</div>
              <div class="row-desc">Spoken replies synced live with pill subtitles.</div>
            </div>
            <div class="row-right">
              <button id="btn-tts" class="pill-btn" onclick="ctrl('toggle_tts')">Voice: On</button>
            </div>
          </div>
          <div class="row">
            <div class="row-left">
              <div class="row-title">Floating Subtitle Bar</div>
              <div class="row-desc">Translucent notch pill with waveform &amp; 2-line live subtitles.</div>
            </div>
            <div class="row-right">
              <button class="pill-btn" onclick="sysAction('toggle_hud')">Show / Hide Pill</button>
            </div>
          </div>
          <div class="row">
            <div class="row-left">
              <div class="row-title">Voice Shutdown Keyword</div>
              <div class="row-desc">Say this aloud anytime to stop listening and close Friday cleanly.</div>
            </div>
            <div class="row-right">
              <span class="keycap-pill">"Go to sleep"</span>
            </div>
          </div>
          <div class="row">
            <div class="row-left">
              <div class="row-title">Local-Only Mode</div>
              <div class="row-desc">Block all cloud AI (Gemini) requests centrally; keep inference 100% on-device.</div>
            </div>
            <div class="row-right">
              <button id="btn-local-only" class="pill-btn" onclick="toggleLocalOnly()">Off</button>
            </div>
          </div>
        </div>

        <div class="sec-label">Gmail Bridge (Read-Only · Apps Script)</div>
        <div class="group-card">
          <div class="row">
            <div class="row-left">
              <div class="row-title">Gmail Reader <span class="badge-mini" id="gmail-badge">Not Set</span> <span class="badge-mini" id="gmail-sec-badge">No Secret</span></div>
              <div class="row-desc" id="gmail-msg">Strictly read-only (never sends/deletes). Stored privately in .env — never pushed to GitHub.</div>
            </div>
            <div class="row-right">
              <button class="pill-btn" onclick="testGmail()">Test</button>
            </div>
          </div>
          <div class="row">
            <input class="txt-inp" id="gmail-url" placeholder="https://script.google.com/macros/s/.../exec" style="flex:1.4;min-width:190px;">
            <input class="txt-inp" id="gmail-secret" type="password" placeholder="FRIDAY_SECRET passphrase" style="flex:1;min-width:140px;">
            <button class="pill-btn active" onclick="saveGmailSettings()">Save</button>
          </div>
        </div>
      </section>

      <section class="page" id="tab-roadmap">
        <div class="page-header">
          <h1 class="page-title">Live Roadmap</h1>
          <div class="row-right">
            <span class="badge-mini ok" id="roadmap-provider-badge">Local AI</span>
            <button class="pill-btn" title="Discard heard audio and reset listening (Option + R)" onclick="ctrl('reset_listening')">Reset Listening</button>
            <button class="pill-btn" onclick="ctrl('stop_speech')">Stop Speech</button>
            <span class="ms" id="sub-meta">Ready</span>
          </div>
        </div>

        <div class="group-card" style="padding: 14px 16px; margin-bottom: 14px;">
          <div class="rail-wrap">
            <div class="rail-bg"></div>
            <div class="rail-fill" id="rail-fill"></div>
            <div class="nodes" id="roadmap"></div>
          </div>
        </div>

        <div class="group-card" style="padding: 16px;">
          <div class="utt" id="utterance">Waiting for speech...</div>
          <div class="out" id="output"></div>
          <div id="confirm-bar" class="row" style="display:none;padding:10px 0 4px 0;border:none;">
            <div class="row-left">
              <div class="row-desc" id="confirm-msg" style="color:var(--warn);"></div>
            </div>
            <div class="row-right">
              <button class="pill-btn active" id="btn-confirm-yes" onclick="runPhrase('yes')">Allow</button>
              <button class="pill-btn" onclick="runPhrase('no')">Cancel</button>
            </div>
          </div>
          <form class="cmd-form" onsubmit="sendCmd(event)">
            <input class="txt-inp" type="text" id="cmd-input" placeholder="Ask Friday anything, summarize open PDF, or type a Mac command...">
            <button class="pill-btn active" type="submit">Run</button>
          </form>
        </div>
      </section>

      <section class="page" id="tab-macros">
        <div class="page-header">
          <h1 class="page-title">Macros</h1>
        </div>
        <div class="sec-label">Custom Voice Phrases</div>
        <div class="group-card" id="macros-list"></div>

        <div class="sec-label">Create Voice Macro</div>
        <div class="group-card" style="padding: 14px 16px;">
          <form class="cmd-form" style="margin-top:0" onsubmit="addMacro(event)">
            <input class="txt-inp" id="macro-phrase" placeholder='Trigger phrase (e.g. "study mode")' required>
            <input class="txt-inp" id="macro-app" placeholder='App to open (e.g. Preview)' required>
            <button class="pill-btn active" type="submit">Add Macro</button>
          </form>
        </div>
      </section>

      <section class="page" id="tab-history">
        <div class="page-header">
          <h1 class="page-title">History</h1>
        </div>
        <div class="group-card" id="recent"></div>
      </section>

      <section class="page" id="tab-models">
        <div class="page-header">
          <h1 class="page-title">Models</h1>
          <button class="pill-btn" onclick="refreshHealth()">Refresh Status</button>
        </div>

        <div class="model-box">
          <div class="model-box-head">Local AI Brain (Ollama)</div>
          <div class="model-box-sub">Runs locally on your Apple Silicon Mac for fast commands, offline PDF analysis, and Q&amp;A.</div>
          <div class="model-grid">
            <div class="mcard" id="mcard-4b" onclick="setModel('qwen3.5:4b')">
              <div class="mcard-top">Fast <span class="badge-mini" id="badge-4b">Recommended</span></div>
              <div class="mcard-name">Qwen 3.5 4B</div>
              <div class="mcard-desc">Sub-second voice replies &amp; vision fallback at ~30 tok/s.</div>
            </div>
            <div class="mcard" id="mcard-9b" onclick="setModel('qwen3.5:latest')">
              <div class="mcard-top">Most Accurate <span class="badge-mini" id="badge-9b">9B</span></div>
              <div class="mcard-name">Qwen 3.5 9B</div>
              <div class="mcard-desc">Deeper reasoning on multi-step tools and long PDFs.</div>
            </div>
            <div class="mcard" id="mcard-gemini" onclick="showTab('about')">
              <div class="mcard-top">Cloud + Search <span class="badge-mini" id="badge-gemini">Check</span></div>
              <div class="mcard-name">Gemini Flash</div>
              <div class="mcard-desc">Grounded live web answers when GEMINI_API_KEY is set.</div>
            </div>
          </div>
        </div>

        <div class="model-box">
          <div class="model-box-head">Speech &amp; Voice Pipeline</div>
          <div class="model-box-sub">Downloaded once into Application Support with SHA-256 verification and zero cloud audio uploads.</div>
          <div class="model-grid">
            <div class="mcard selected" onclick="sysAction('download_models_stt')">
              <div class="mcard-top">Speech-to-Text <span class="badge-mini" id="badge-stt">Check</span></div>
              <div class="mcard-name">Parakeet TDT 0.6B v3</div>
              <div class="mcard-desc" id="desc-stt">On-device Sherpa ONNX + Silero VAD (~640 MB download).</div>
            </div>
            <div class="mcard" id="mcard-kokoro" onclick="setTTS('kokoro')">
              <div class="mcard-top">Neural Voice <span class="badge-mini" id="badge-kokoro">Active</span></div>
              <div class="mcard-name">Kokoro ONNX</div>
              <div class="mcard-desc" id="desc-tts">Natural expressive speech (af_bella, ~196 MB) with subtitles.</div>
            </div>
            <div class="mcard" id="mcard-say" onclick="setTTS('macos_say')">
              <div class="mcard-top">System Voice <span class="badge-mini" id="badge-say">Instant</span></div>
              <div class="mcard-name">macOS Say</div>
              <div class="mcard-desc">Zero-download built-in Apple speech synthesis.</div>
            </div>
          </div>
          <div class="row-right" style="margin-top:12px;">
            <button class="pill-btn" id="btn-dl-kokoro" onclick="sysAction('download_models_tts')">Download Kokoro Voice</button>
            <button class="pill-btn" id="btn-pull-qwen" onclick="sysAction('pull_ollama_qwen')">Pull Ollama Qwen 4B</button>
            <button class="pill-btn" id="btn-get-ollama" style="display:none" onclick="sysAction('open_ollama_download')">Install Ollama.app</button>
          </div>
        </div>
      </section>

      <section class="page" id="tab-memory">
        <div class="page-header">
          <h1 class="page-title">Memory</h1>
        </div>
        <div class="sec-label">Remembered Facts</div>
        <div class="group-card" id="memory-list"></div>

        <div class="sec-label">Add Fact</div>
        <div class="group-card" style="padding: 14px 16px;">
          <form class="cmd-form" style="margin-top:0" onsubmit="addMemory(event)">
            <input class="txt-inp" id="mem-key" placeholder="Key (e.g. favorite browser)" required>
            <input class="txt-inp" id="mem-val" placeholder="Value (e.g. Safari)" required>
            <button class="pill-btn active" type="submit">Save</button>
          </form>
        </div>
      </section>

      <section class="page" id="tab-about">
        <div class="page-header">
          <h1 class="page-title">About</h1>
          <span class="ms" id="about-ver">Friday v2.0.0</span>
        </div>

        <div class="sec-label">macOS Permissions</div>
        <div class="group-card">
          <div class="row">
            <div class="row-left">
              <div class="row-title">Microphone</div>
              <div class="row-desc">Required for hands-free listening &amp; voice commands.</div>
            </div>
            <div class="row-right">
              <button class="pill-btn" onclick="sysAction('open_privacy_mic')">Open Settings</button>
            </div>
          </div>
          <div class="row">
            <div class="row-left">
              <div class="row-title">Accessibility <span class="badge-mini" id="perm-ax">Check</span></div>
              <div class="row-desc">Required for window snapping, clicking UI buttons, and Finder/Preview inspection.</div>
            </div>
            <div class="row-right">
              <button class="pill-btn" onclick="sysAction('open_privacy_accessibility')">Open Settings</button>
            </div>
          </div>
          <div class="row">
            <div class="row-left">
              <div class="row-title">Screen Recording <span class="badge-mini" id="perm-scr">Check</span></div>
              <div class="row-desc">Required for visual screen Q&amp;A ("What am I seeing right now?").</div>
            </div>
            <div class="row-right">
              <button class="pill-btn" onclick="sysAction('open_privacy_screen')">Open Settings</button>
            </div>
          </div>
        </div>

        <div class="sec-label">Storage &amp; Runtime</div>
        <div class="group-card">
          <div class="row">
            <div class="row-left"><div class="row-title">Data Directory</div></div>
            <div class="row-right"><span class="ms" id="about-data" style="user-select:text"></span></div>
          </div>
          <div class="row">
            <div class="row-left"><div class="row-title">Config File</div></div>
            <div class="row-right"><span class="ms" id="about-cfg" style="user-select:text"></span></div>
          </div>
        </div>
      </section>

    </div>
  </main>
</div>

<script>
function esc(s){ return String(s||'').replace(/[&<>"]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }

function showTab(name) {
  document.querySelectorAll('.page').forEach(p => p.classList.toggle('active', p.id === 'tab-' + name));
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === name));
  try { localStorage.setItem('friday_tab', name); } catch {}
}

let cachedCfg = null;

function renderConfig(cfg) {
  cachedCfg = cfg;
  const sc = cfg.shortcuts || {};
  const setVal = (id, v) => { const el = document.getElementById(id); if (el && v) el.value = v; };
  setVal('sc-invoke', sc.invoke);
  setVal('sc-behavior', sc.behavior);
  setVal('sc-cancel', sc.cancel);
  setVal('sc-reset', sc.reset_listening);
  setVal('sc-hud', sc.toggle_hud);
  setVal('sc-paste', sc.paste_last);

  const m = cfg.models || {};
  document.getElementById('mcard-4b').classList.toggle('selected', m.local_model === 'qwen3.5:4b');
  document.getElementById('mcard-9b').classList.toggle('selected', m.local_model === 'qwen3.5:latest');
  document.getElementById('mcard-kokoro').classList.toggle('selected', m.tts_engine === 'kokoro');
  document.getElementById('mcard-say').classList.toggle('selected', m.tts_engine === 'macos_say');

  const gBadge = document.getElementById('badge-gemini');
  gBadge.textContent = m.gemini_configured ? 'Key Set' : 'No Key';
  gBadge.className = 'badge-mini ' + (m.gemini_configured ? 'ok' : 'warn');

  document.getElementById('badge-kokoro').textContent = m.tts_engine === 'kokoro' ? 'Active' : 'Use';
  document.getElementById('badge-say').textContent = m.tts_engine === 'macos_say' ? 'Active' : 'Use';

  const perms = cfg.permissions || {};
  const pAx = document.getElementById('perm-ax');
  pAx.textContent = perms.accessibility ? 'Granted' : 'Needs Access';
  pAx.className = 'badge-mini ' + (perms.accessibility ? 'ok' : 'warn');

  const pScr = document.getElementById('perm-scr');
  pScr.textContent = perms.screen_recording ? 'Granted' : 'Needs Access';
  pScr.className = 'badge-mini ' + (perms.screen_recording ? 'ok' : 'warn');

  document.getElementById('about-data').textContent = cfg.data_dir || '';
  document.getElementById('about-cfg').textContent = cfg.config_file || '';

  const macros = cfg.macros || {};
  const macroKeys = Object.keys(macros);
  document.getElementById('macros-list').innerHTML = macroKeys.map(k => `
    <div class="row">
      <div class="row-left">
        <div class="row-title">"${esc(k)}"</div>
        <div class="row-desc">${esc((macros[k]||[]).map(s => s.action + (s.params && s.params.app_name ? ' ('+s.params.app_name+')' : '')).join(' → '))}</div>
      </div>
      <div class="row-right">
        <button class="pill-btn" onclick="runPhrase(${JSON.stringify(k)})">Run</button>
        <button class="reset-btn" title="Remove" onclick="deleteMacro(${JSON.stringify(k)})">×</button>
      </div>
    </div>`).join('') || '<div class="row"><div class="row-desc">No macros configured yet.</div></div>';

  const mem = cfg.memory || {};
  const memKeys = Object.keys(mem);
  document.getElementById('memory-list').innerHTML = memKeys.map(k => `
    <div class="row">
      <div class="row-left">
        <div class="row-title">${esc(k)}</div>
        <div class="row-desc">${esc(mem[k])}</div>
      </div>
      <div class="row-right">
        <button class="reset-btn" title="Forget" onclick="forgetMemory(${JSON.stringify(k)})">×</button>
      </div>
    </div>`).join('') || '<div class="row"><div class="row-desc">No saved facts yet. Say "remember my ..." anytime.</div></div>';

  const shortModel = (m.local_model || 'qwen3.5:4b').replace('qwen3.5:latest', 'Qwen 9B').replace('qwen3.5:4b', 'Qwen 4B');
  document.getElementById('footer-label').textContent = 'Parakeet · ' + shortModel;

  const gm = cfg.integrations || {};
  const gmBadge = document.getElementById('gmail-badge');
  const gmSecBadge = document.getElementById('gmail-sec-badge');
  const gmUrl = document.getElementById('gmail-url');
  const gmSecInp = document.getElementById('gmail-secret');
  if (gmUrl && gm.gmail_script_url !== undefined) gmUrl.value = gm.gmail_script_url || '';
  if (gmSecInp) gmSecInp.placeholder = gm.gmail_secret_configured ? '•••••••• (Saved — leave blank to keep)' : 'FRIDAY_SECRET passphrase';
  if (gmBadge) {
    gmBadge.textContent = gm.gmail_configured ? 'URL Set' : 'Not Set';
    gmBadge.className = 'badge-mini ' + (gm.gmail_configured ? 'ok' : 'warn');
  }
  if (gmSecBadge) {
    gmSecBadge.textContent = gm.gmail_secret_configured ? 'Secret Set' : 'No Secret';
    gmSecBadge.className = 'badge-mini ' + (gm.gmail_secret_configured ? 'ok' : 'warn');
  }

  if (cfg.privacy) updateLocalOnlyUI(!!cfg.privacy.local_only);
  if (cfg.model_status) updateModelSetupUI(cfg.model_status);
}

function updateModelSetupUI(ms) {
  if (!ms) return;
  const sttReady = !!ms.stt_ready;
  const ttsReady = !!ms.tts_ready;
  const busy = !!ms.downloading;
  const err = ms.error || '';

  const sttBadge = document.getElementById('badge-stt');
  if (sttBadge) {
    sttBadge.textContent = sttReady ? 'Ready' : (busy ? 'Downloading' : 'Download');
    sttBadge.className = 'badge-mini ' + (sttReady ? 'ok' : 'warn');
  }
  const btnKokoro = document.getElementById('btn-dl-kokoro');
  if (btnKokoro) btnKokoro.style.display = ttsReady ? 'none' : 'inline-block';
  const btnOllama = document.getElementById('btn-get-ollama');
  if (btnOllama) btnOllama.style.display = ms.ollama_installed ? 'none' : 'inline-block';

  const banner = document.getElementById('setup-banner');
  const pbarWrap = document.getElementById('setup-pbar-wrap');
  const pbar = document.getElementById('setup-pbar');
  const stext = document.getElementById('setup-text');
  const btnAll = document.getElementById('btn-dl-all');
  const btnStt = document.getElementById('btn-dl-stt');

  if (!banner) return;
  const showBanner = !sttReady || busy || !!err;
  banner.style.display = showBanner ? 'block' : 'none';
  if (!showBanner) return;

  if (busy) {
    pbarWrap.style.display = 'block';
    pbar.style.width = (ms.pct || 0) + '%';
    const mbDone = ((ms.bytes_done || 0) / (1024*1024)).toFixed(1);
    const mbTot = ((ms.bytes_total || 0) / (1024*1024)).toFixed(0);
    stext.textContent = `Downloading ${ms.current_file || 'models'} (${ms.file_index || 0}/${ms.file_count || 1}) — ${ms.pct || 0}%` + (ms.bytes_total ? ` · ${mbDone}/${mbTot} MB` : '');
    if (btnAll) btnAll.disabled = true;
    if (btnStt) btnStt.disabled = true;
  } else if (err) {
    pbarWrap.style.display = 'none';
    stext.textContent = `Download error: ${err}. Click to retry.`;
    if (btnAll) btnAll.disabled = false;
    if (btnStt) btnStt.disabled = false;
  } else {
    pbarWrap.style.display = 'none';
    stext.textContent = 'Download on-device Parakeet STT (~640 MB) & Kokoro Voice (~196 MB) once to enable hands-free speech.';
    if (btnAll) btnAll.disabled = false;
    if (btnStt) btnStt.disabled = false;
  }
}

function updateLocalOnlyUI(enabled) {
  const btn = document.getElementById('btn-local-only');
  if (!btn) return;
  btn.textContent = enabled ? 'On · Private' : 'Off';
  btn.classList.toggle('active', !!enabled);
}

function updateProviderBadge(mode, localOnly) {
  const txt = localOnly ? 'Local-Only' : (mode === 'cloud' ? 'Cloud AI · Gemini' : (mode === 'blocked' ? 'Cloud Blocked' : 'Local AI'));
  const cls = 'badge-mini ' + (mode === 'cloud' && !localOnly ? 'warn' : 'ok');
  ['provider-badge', 'roadmap-provider-badge'].forEach(id => {
    const el = document.getElementById(id);
    if (el) { el.textContent = txt; el.className = cls; }
  });
}

function toggleLocalOnly() {
  const cur = !!(cachedCfg && cachedCfg.privacy && cachedCfg.privacy.local_only);
  postSettings({privacy: {local_only: !cur}});
}

function render(d) {
  const st = d.overall_state || 'idle';
  document.getElementById('eq').className = 'eq ' + st;
  const fdot = document.getElementById('footer-dot');
  if (fdot) fdot.className = 'status-dot ' + st;

  const labels = {idle:'Listening', setup:'Setup needed', hearing:'Hearing speech', thinking:'Thinking', speaking:'Speaking', paused:'Paused', starting:'Starting'};
  document.getElementById('state-text').textContent = labels[st] || st;
  updateProviderBadge(d.provider_mode || 'local', !!d.local_only);
  if (d.local_only !== undefined) updateLocalOnlyUI(!!d.local_only);
  if (d.model_status) updateModelSetupUI(d.model_status);
  document.getElementById('sub-meta').textContent = d.total_ms != null ? Math.round(d.total_ms) + ' ms' : (d.paused ? 'Muted' : (d.subtitle || 'Ready'));

  const btnP = document.getElementById('btn-pause');
  btnP.textContent = d.paused ? 'Resume Listening' : 'Pause Mic';
  btnP.classList.toggle('active', !d.paused);

  const btnT = document.getElementById('btn-tts');
  btnT.textContent = d.tts_enabled ? 'Voice: On' : 'Voice: Off';
  btnT.classList.toggle('active', !!d.tts_enabled);

  const cbar = document.getElementById('confirm-bar');
  if (cbar) {
    const pc = d.pending_confirmation;
    if (pc && pc.prompt) {
      cbar.style.display = 'flex';
      document.getElementById('confirm-msg').textContent = pc.prompt;
      document.getElementById('btn-confirm-yes').textContent = pc.type === 'cloud_consent' ? 'Allow Cloud AI' : 'Yes, Proceed';
    } else {
      cbar.style.display = 'none';
    }
  }

  const stages = d.stages || [];
  let doneIdx = 0;
  stages.forEach((s, i) => { if (s.status === 'done' || s.status === 'active') doneIdx = i; });
  const pct = stages.length > 1 ? Math.round((doneIdx / (stages.length - 1)) * 82) : 0;
  document.getElementById('rail-fill').style.width = pct + '%';

  document.getElementById('roadmap').innerHTML = stages.map(s => `
    <div class="n ${esc(s.status)}">
      <div class="ndot"></div>
      <div class="ntitle">${esc(s.title)}</div>
      <div class="ndetail">${esc(s.ms != null ? Math.round(s.ms)+' ms' : s.detail)}</div>
    </div>`).join('');

  document.getElementById('utterance').textContent = d.utterance ? `"${d.utterance}"` : 'Waiting for speech...';
  const outEl = document.getElementById('output');
  outEl.className = 'out' + (st === 'speaking' && d.subtitle ? ' speaking' : '');
  outEl.textContent = (st === 'speaking' && d.subtitle) ? d.subtitle : (d.stream_preview || d.output || '');

  document.getElementById('recent').innerHTML = (d.recent || []).slice(0, 15).map(r => `
    <div class="hist-item">
      <div>
        <div class="hist-q">${esc(r.input)}</div>
        <div class="hist-a">${esc(r.output || '')}</div>
      </div>
      <span class="ms">${esc(r.engine || '')}${r.latency_ms ? ' · ' + Math.round(r.latency_ms) + ' ms' : ''}</span>
    </div>`).join('') || '<div class="row"><div class="row-desc">No recent commands yet.</div></div>';
}

async function ctrl(action) {
  await fetch('/api/control', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action})});
}
async function sysAction(action) {
  await fetch('/api/system', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action})});
}
async function runPhrase(cmd) {
  await fetch('/api/control', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({command: cmd})});
}
async function sendCmd(e) {
  e.preventDefault();
  const inp = document.getElementById('cmd-input');
  const cmd = inp.value.trim();
  if (!cmd) return;
  inp.value = '';
  await runPhrase(cmd);
}

async function postSettings(patch) {
  const r = await fetch('/api/settings', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(patch)});
  if (r.ok) renderConfig(await r.json());
}
function saveShortcuts() {
  postSettings({shortcuts: {
    invoke: document.getElementById('sc-invoke').value,
    behavior: document.getElementById('sc-behavior').value,
    cancel: document.getElementById('sc-cancel').value,
    reset_listening: document.getElementById('sc-reset').value,
    toggle_hud: document.getElementById('sc-hud').value,
    paste_last: document.getElementById('sc-paste').value,
  }});
}
function resetShortcut(field, val) {
  const map = {invoke:'sc-invoke', cancel:'sc-cancel', reset_listening:'sc-reset', toggle_hud:'sc-hud', paste_last:'sc-paste'};
  const el = document.getElementById(map[field]);
  if (el) { el.value = val; saveShortcuts(); }
}
function setModel(m) { postSettings({local_model: m}); }
function setTTS(t) { postSettings({tts_engine: t}); }
function refreshHealth() { postSettings({refresh_health: true}); }
function addMacro(e) {
  e.preventDefault();
  const phrase = document.getElementById('macro-phrase').value.trim();
  const app = document.getElementById('macro-app').value.trim();
  if (!phrase || !app) return;
  document.getElementById('macro-phrase').value = '';
  document.getElementById('macro-app').value = '';
  postSettings({add_macro: {phrase, steps: [{action:'open_app', params:{app_name: app}}]}});
}
function deleteMacro(phrase) { postSettings({delete_macro: phrase}); }
function addMemory(e) {
  e.preventDefault();
  const key = document.getElementById('mem-key').value.trim();
  const value = document.getElementById('mem-val').value.trim();
  if (!key || !value) return;
  document.getElementById('mem-key').value = '';
  document.getElementById('mem-val').value = '';
  postSettings({remember: {key, value}});
}
function forgetMemory(key) { postSettings({forget: key}); }
async function saveGmailSettings() {
  const url = (document.getElementById('gmail-url').value || '').trim();
  const secEl = document.getElementById('gmail-secret');
  const sec = (secEl.value || '').trim();
  const patch = {gmail_script_url: url};
  if (sec) patch.gmail_script_secret = sec;
  await postSettings(patch);
  secEl.value = '';
  secEl.type = 'password';
  document.getElementById('gmail-msg').textContent = url ? 'Saved privately to .env (not in Git). Click Test to verify.' : 'Cleared Gmail URL (using Apple Mail fallback).';
}
async function testGmail() {
  const msg = document.getElementById('gmail-msg');
  msg.textContent = 'Testing Gmail bridge...';
  const r = await fetch('/api/system', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action:'test_gmail'})});
  const d = await r.json();
  if (d.status === 'success') {
    const info = d.data || {};
    msg.textContent = `Connected (${info.email || 'Gmail'}) — ${info.totalUnread ?? 0} unread emails.`;
  } else {
    msg.textContent = 'Test failed: ' + (d.error || 'Check URL and Web App access = Anyone.');
  }
}

try {
  const savedTab = localStorage.getItem('friday_tab');
  if (savedTab && document.getElementById('tab-' + savedTab)) showTab(savedTab);
} catch {}

fetch('/api/state').then(r=>r.json()).then(render);
fetch('/api/config').then(r=>r.json()).then(renderConfig).catch(()=>{});
const es = new EventSource('/events');

document.addEventListener('keydown', (e) => {
  if (e.code !== 'Space' || e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return;
  const ae = document.activeElement;
  const tag = ae ? ae.tagName : '';
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (ae && ae.isContentEditable)) return;
  e.preventDefault();
  ctrl('smart_pause');
});
es.onmessage = ev => { try { render(JSON.parse(ev.data)); } catch {} };
</script>
</body>
</html>
"""


class DashboardServer:
    """Lightweight aiohttp server hosting the live SSE Desktop UI, settings API & webhooks."""

    def __init__(
        self,
        tracker: PipelineTracker,
        port: int = 9876,
        execute_handler: Callable[[str], Awaitable[str]] | None = None,
        control_handler: Callable[[str], Awaitable[dict[str, Any]]] | None = None,
        transcribe_handler: Callable[[web.Request], Awaitable[web.Response]] | None = None,
        config_handler: Callable[[], dict[str, Any]] | None = None,
        settings_handler: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        system_handler: Callable[[str], Awaitable[dict[str, Any]]] | None = None,
    ) -> None:
        self.tracker = tracker
        self.port = port
        self.execute_handler = execute_handler
        self.control_handler = control_handler
        self.transcribe_handler = transcribe_handler
        self.config_handler = config_handler
        self.settings_handler = settings_handler
        self.system_handler = system_handler
        self._runner: web.AppRunner | None = None
        self._closing = False
        self._open_streams: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[str]]] = []

    async def _handle_dashboard(self, _: web.Request) -> web.Response:
        return web.Response(text=DASHBOARD_HTML, content_type="text/html")

    async def _handle_state(self, _: web.Request) -> web.Response:
        return web.json_response(self.tracker.snapshot())

    async def _handle_events(self, request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
        await resp.prepare(request)
        loop = asyncio.get_running_loop()
        q = self.tracker.subscribe(loop)
        entry = (loop, q)
        self._open_streams.append(entry)
        try:
            init = json.dumps(self.tracker.snapshot())
            await resp.write(f"data: {init}\n\n".encode())
            while not self._closing:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15.0)
                    if msg == "__CLOSE__":
                        break
                    await resp.write(f"data: {msg}\n\n".encode())
                except asyncio.TimeoutError:
                    await resp.write(b": keepalive\n\n")
        except (asyncio.CancelledError, ConnectionResetError, Exception):
            pass
        finally:
            if entry in self._open_streams:
                self._open_streams.remove(entry)
            self.tracker.unsubscribe(loop, q)
        return resp

    async def _handle_control(self, request: web.Request) -> web.Response:
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)

        cmd = str(data.get("command", "")).strip()
        if cmd and self.execute_handler:
            asyncio.create_task(self.execute_handler(cmd))
            return web.json_response({"ok": True, "queued": cmd})

        action = str(data.get("action", "")).strip()
        if action and self.control_handler:
            res = await self.control_handler(action)
            return web.json_response({"ok": True, **res})

        return web.json_response({"ok": False, "error": "Nothing to do"}, status=400)

    async def _handle_execute(self, request: web.Request) -> web.Response:
        if not self.execute_handler:
            return web.json_response({"ok": False, "error": "No execute handler"}, status=501)
        try:
            data = await request.json()
            cmd = str(data.get("command", "")).strip()
        except Exception:
            cmd = (await request.text()).strip()
        if not cmd:
            return web.json_response({"ok": False, "error": "Missing command"}, status=400)
        output = await self.execute_handler(cmd)
        return web.json_response({"ok": True, "command": cmd, "output": output})

    async def _handle_transcribe(self, request: web.Request) -> web.Response:
        if self.transcribe_handler:
            return await self.transcribe_handler(request)
        return web.json_response({"ok": False, "error": "Hush webhook inactive in direct_mic mode"}, status=200)

    async def _handle_config(self, _: web.Request) -> web.Response:
        if not self.config_handler:
            return web.json_response({})
        return web.json_response(self.config_handler())

    async def _handle_settings(self, request: web.Request) -> web.Response:
        if not self.settings_handler:
            return web.json_response({"ok": False}, status=501)
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)
        updated = await self.settings_handler(data)
        return web.json_response(updated)

    async def _handle_system(self, request: web.Request) -> web.Response:
        if not self.system_handler:
            return web.json_response({"ok": False}, status=501)
        try:
            data = await request.json()
            action = str(data.get("action", "")).strip()
        except Exception:
            return web.json_response({"ok": False}, status=400)
        res = await self.system_handler(action)
        return web.json_response({"ok": True, **res})

    async def start(self) -> None:
        if self._runner is not None:
            return
        self._closing = False
        app = web.Application()
        app.router.add_get("/", self._handle_dashboard)
        app.router.add_get("/dashboard", self._handle_dashboard)
        app.router.add_get("/api/state", self._handle_state)
        app.router.add_get("/api/config", self._handle_config)
        app.router.add_get("/events", self._handle_events)
        app.router.add_post("/api/control", self._handle_control)
        app.router.add_post("/api/settings", self._handle_settings)
        app.router.add_post("/api/system", self._handle_system)
        app.router.add_post("/execute", self._handle_execute)
        app.router.add_post("/transcribe", self._handle_transcribe)

        self._runner = web.AppRunner(app)
        await self._runner.setup()

        base_port = int(self.port or 9876)
        candidates = list(range(base_port, base_port + 25)) + [0]
        last_err: OSError | None = None
        for cand in candidates:
            site = web.TCPSite(self._runner, "127.0.0.1", cand, reuse_address=True)
            try:
                await site.start()
                sockets = getattr(getattr(site, "_server", None), "sockets", None) or []
                if sockets:
                    self.port = int(sockets[0].getsockname()[1])
                elif cand > 0:
                    self.port = cand
                if self.port != base_port:
                    logger.warning(f"Port {base_port} busy; dashboard bound cleanly to http://127.0.0.1:{self.port}/dashboard")
                else:
                    logger.info(f"Live Roadmap Dashboard ready at http://127.0.0.1:{self.port}/dashboard")
                return
            except OSError as exc:
                last_err = exc
                continue

        await self._runner.cleanup()
        self._runner = None
        if last_err is not None:
            raise last_err

    async def stop(self) -> None:
        self._closing = True
        for loop, q in list(self._open_streams):
            if not loop.is_closed():
                loop.call_soon_threadsafe(PipelineTracker._push_queue, q, "__CLOSE__")
        if self._runner:
            await self._runner.cleanup()
            self._runner = None
