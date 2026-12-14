"""
Mac system actions — the things Friday can actually DO on your Mac.
Each action is an async function that returns a human-readable result string.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import difflib
import logging
import os
import re
import shlex
import subprocess
import threading
import urllib.parse
from pathlib import Path
from typing import Any, Awaitable, Callable

from engines.base import resolve_action_name

logger = logging.getLogger("friday.actions")

# ── Action registry, Verification & Risk Categories ──────────────


@dataclasses.dataclass
class VerificationResult:
    """Outcome of a post-action verification check."""

    verified: bool
    detail: str = ""
    retryable: bool = False


_ACTIONS: dict[str, Callable[..., Awaitable[str]]] = {}
_VERIFIERS: dict[str, Callable[[dict[str, Any], str], Awaitable[VerificationResult]]] = {}
ACTION_RISK_LEVELS: dict[str, str] = {}
ACTION_IDEMPOTENT: dict[str, bool] = {}
ACTION_MAX_RETRIES: dict[str, int] = {}

_ACTION_ERROR_PREFIXES = (
    "unknown action:",
    "action failed:",
    "blocked:",
    "i couldn't find an app",
    "could not ",
    "failed to ",
    "web search failed",
    "screenshot failed",
    "gmail search failed",
    "accessibility permission required",
    "no active application",
    "no focused window",
    "unknown snap position",
    "unknown window command",
    "provide both ",
    "invalid ",
    "split screen failed",
    "no app name provided",
    "no url provided",
    "no search query provided",
    "no reminder text provided",
    "no text provided",
    "no ui target provided",
    "no notification message provided",
    "timer needs a positive",
    "tell me what to remember",
)

_SAFE_READONLY_BINS = frozenset({
    "pwd", "date", "whoami", "uptime", "sw_vers", "uname", "df", "ps", "pgrep", "which", "ls",
})
_BLOCKED_BINS = frozenset({
    "rm", "rmdir", "srm", "unlink", "shred", "mv", "cp", "chmod", "chown", "chflags",
    "ln", "mkdir", "touch", "truncate", "dd", "mkfs",
    "sudo", "su", "doas", "kill", "killall", "pkill",
    "shutdown", "reboot", "halt", "poweroff",
    "sh", "bash", "zsh", "dash", "ksh", "csh", "tcsh", "fish",
    "env", "xargs", "eval", "exec", "source", "command", "nohup",
    "python", "python2", "python3", "osascript", "perl", "ruby", "node", "npx", "swift",
    "pip", "pip3", "brew", "curl", "wget", "nc", "ncat", "ssh", "scp", "rsync", "sftp", "ftp",
    "diskutil", "pmset", "launchctl", "defaults", "security", "networksetup", "sqlite3",
    "dscl", "nvram", "csrutil", "find", "tar", "zip", "unzip",
})
_SCRIPT_EXTS = (
    ".sh", ".zsh", ".bash", ".dash", ".command", ".py", ".pyc", ".scpt",
    ".applescript", ".rb", ".pl", ".js", ".ts", ".fish", ".ksh",
)
_SHELL_METACHAR_RE = re.compile(r"[;&|`$><\n\r\x00]")
_SENSITIVE_PATH_RE = re.compile(
    r"(?:/\.ssh|/\.env\b|\.env\b|id_rsa|id_ed25519|keychain|friday_memory\.db|"
    r"\.hush_backup|~/downloads|~/documents|/downloads\b|/documents\b|/etc/|/system/)",
    re.I,
)
_CLICK_SENSITIVE_RE = re.compile(
    r"\b(delete|remove|erase|empty|send|submit|purchase|buy|pay|confirm|quit|shut\s*down|restart|reset|format|overwrite)\b",
    re.I,
)


def _as_quote(val: str) -> str:
    """Safely escape a value interpolated inside an AppleScript double-quoted string."""
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", str(val or ""))
    return cleaned.replace("\\", "\\\\").replace('"', '\\"')


def inspect_shell_command(command: str, allow_shell: bool = False) -> tuple[str, list[str], str]:
    """
    Strictly validate a shell command without invoking a shell interpreter.
    Returns (risk, argv, reason) where risk in {'safe', 'sensitive', 'destructive', 'blocked'}.
    """
    raw = (command or "").strip()
    if not raw:
        return "blocked", [], "No command provided."
    if _SHELL_METACHAR_RE.search(raw):
        return "blocked", [], "Command chaining, pipes, redirections, and subshells are blocked."

    try:
        argv = shlex.split(raw)
    except ValueError:
        return "blocked", [], "Malformed command syntax."
    if not argv:
        return "blocked", [], "No command provided."

    prog = Path(argv[0]).name.lower()
    if prog.endswith(_SCRIPT_EXTS) or any(tok.lower().endswith(_SCRIPT_EXTS) for tok in argv):
        return "blocked", [], "Direct script execution via run_shell is blocked."

    if prog in _BLOCKED_BINS or any(Path(tok).name.lower() in _BLOCKED_BINS for tok in argv[:2]):
        return (
            "blocked",
            [],
            f"Shell execution of '{prog}' is restricted for safety. Use a built-in Friday Mac action instead.",
        )

    joined_args = " ".join(argv)
    if _SENSITIVE_PATH_RE.search(joined_args):
        return (
            "blocked",
            [],
            "Direct run_shell access to Downloads, Documents, credentials, or system paths is restricted. Use built-in Friday actions instead.",
        )

    if prog not in _SAFE_READONLY_BINS:
        if not allow_shell:
            return (
                "blocked",
                [],
                f"Arbitrary shell command '{prog}' is disabled by default. Use a built-in Friday Mac action instead.",
            )
        return "sensitive", argv, f"run read-only command '{prog}'"

    return "sensitive", argv, f"run system inspection command '{prog}'"


_SAFE_ROUTER_OR_MEMORY_ACTIONS = frozenset({
    "study_file",
    "ask_screen",
    "summarize_webpage",
    "morning_briefing",
    "smart_clipboard",
    "smart_note",
    "smart_search",
    "remember",
    "forget",
})


def get_action_risk(name: str, params: dict[str, Any] | None = None, allow_shell: bool = False) -> str:
    """Return canonical action risk level: 'safe', 'sensitive', 'destructive', or 'blocked'."""
    canonical = resolve_action_name(str(name or ""))
    p = params or {}

    if canonical == "run_shell":
        risk, _, _ = inspect_shell_command(str(p.get("command", "")), allow_shell=allow_shell)
        return risk
    if canonical in ("empty_trash", "eject_drives"):
        return "destructive"
    if canonical in ("close_app", "lock_screen", "sleep_display"):
        return "sensitive"
    if canonical == "window_control":
        cmd = str(p.get("command", "")).lower().strip()
        return "sensitive" if cmd in ("close", "close_window", "hide") else "safe"
    if canonical == "toggle_wifi":
        state = str(p.get("state", "toggle")).lower().strip()
        return "sensitive" if state in ("off", "false", "disable", "disabled") else "safe"
    if canonical == "ui_click":
        target = str(p.get("target", ""))
        return "sensitive" if _CLICK_SENSITIVE_RE.search(target) else "safe"
    if canonical in _SAFE_ROUTER_OR_MEMORY_ACTIONS:
        return "safe"
    return ACTION_RISK_LEVELS.get(canonical, "sensitive" if canonical not in _ACTIONS else "safe")

# Common spoken app name aliases -> exact macOS app names
APP_NAME_ALIASES: dict[str, str] = {
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "vscode": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "code": "Visual Studio Code",
    "iterm": "iTerm",
    "iterm2": "iTerm",
    "music": "Music",
    "apple music": "Music",
    "spotify": "Spotify",
    "finder": "Finder",
    "safari": "Safari",
    "terminal": "Terminal",
    "notes": "Notes",
    "mail": "Mail",
    "calendar": "Calendar",
    "messages": "Messages",
    "slack": "Slack",
    "discord": "Discord",
    "settings": "System Settings",
    "system settings": "System Settings",
    "system preferences": "System Settings",
    "activity monitor": "Activity Monitor",
    "preview": "Preview",
    "chatgpt": "ChatGPT",
    "hush": "Hush",
    "antigravity": "Antigravity",
    "codex": "Codex",
    "cursor": "Cursor",
}

SEARCH_ENGINE_URLS: dict[str, str] = {
    "google": "https://www.google.com/search?q={q}",
    "duckduckgo": "https://duckduckgo.com/?q={q}",
    "ddg": "https://duckduckgo.com/?q={q}",
    "youtube": "https://www.youtube.com/results?search_query={q}",
    "amazon": "https://www.amazon.in/s?k={q}",
    "flipkart": "https://www.flipkart.com/search?q={q}",
    "github": "https://github.com/search?q={q}",
    "perplexity": "https://www.perplexity.ai/search?q={q}",
    "wikipedia": "https://en.wikipedia.org/wiki/Special:Search?search={q}",
}


def action(
    name: str,
    risk: str = "safe",
    *,
    idempotent: bool = False,
    max_retries: int | None = None,
):
    """Decorator to register a Mac action with risk and retry policy metadata."""
    def wrapper(fn: Callable[..., Awaitable[str]]):
        _ACTIONS[name] = fn
        ACTION_RISK_LEVELS[name] = risk if risk in ("safe", "sensitive", "destructive") else "safe"
        ACTION_IDEMPOTENT[name] = bool(idempotent)
        if idempotent:
            ACTION_MAX_RETRIES[name] = 1 if max_retries is None else min(1, max(0, int(max_retries)))
        else:
            ACTION_MAX_RETRIES[name] = 0
        return fn
    return wrapper


def register_verifier(
    name: str,
    fn: Callable[[dict[str, Any], str], Awaitable[VerificationResult]],
) -> None:
    """Register a post-action verification helper for an action."""
    _VERIFIERS[resolve_action_name(name)] = fn


def verifier(name: str):
    """Decorator to register a post-action outcome verifier for an action."""
    def wrapper(fn: Callable[[dict[str, Any], str], Awaitable[VerificationResult]]):
        register_verifier(name, fn)
        return fn
    return wrapper


def is_action_error_result(result: str) -> bool:
    """Return True if an action result string represents a failure or block."""
    low = (result or "").strip().lower()
    if not low:
        return False
    return low.startswith(_ACTION_ERROR_PREFIXES)


def is_idempotent_action(name: str, params: dict[str, Any] | None = None) -> bool:
    """Return True only for actions explicitly registered as safe idempotent ops."""
    canonical = resolve_action_name(name)
    if not ACTION_IDEMPOTENT.get(canonical, False):
        return False
    p = params or {}
    if canonical == "set_volume" and str(p.get("level", "")).strip().startswith(("+", "-")):
        return False
    if canonical == "toggle_dark_mode" and str(p.get("mode", "toggle")).strip().lower() == "toggle":
        return False
    if canonical == "toggle_wifi" and str(p.get("state", "toggle")).strip().lower() == "toggle":
        return False
    return True


def get_action_retry_limit(name: str, params: dict[str, Any] | None = None) -> int:
    """Return max safe retries (at most 1 for safe idempotent ops, 0 for verify-only/non-idempotent)."""
    canonical = resolve_action_name(name)
    if not is_idempotent_action(canonical, params):
        return 0
    if get_action_risk(canonical, params) != "safe":
        return 0
    return min(1, max(0, ACTION_MAX_RETRIES.get(canonical, 0)))


async def verify_action_outcome(
    name: str,
    params: dict[str, Any] | None = None,
    result: str = "",
) -> VerificationResult:
    """Verify post-action OS outcome instead of assuming success."""
    canonical = resolve_action_name(name)
    fn = _VERIFIERS.get(canonical)
    if fn is not None:
        try:
            return await fn(dict(params or {}), result)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(f"Verifier for {canonical} raised: {exc}")
            return VerificationResult(
                verified=False,
                detail=f"Verification check failed for {canonical}: {exc}",
                retryable=False,
            )
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    return VerificationResult(verified=True, detail=result or "Completed.")


async def execute_action(name: str, params: dict[str, Any] | None = None) -> str:
    """Look up and execute an action by name."""
    canonical = resolve_action_name(name)
    fn = _ACTIONS.get(canonical)
    if not fn:
        return f"Unknown action: {name}. Available: {', '.join(_ACTIONS.keys())}"
    try:
        result = await fn(**(params or {}))
        logger.info(f"Action {canonical} -> {result[:120]}")
        return result
    except Exception as exc:
        logger.error(f"Action {canonical} failed: {exc}")
        return f"Action failed: {exc}"


_INSTALLED_APPS_CACHE: dict[str, str] | None = None


def _get_installed_apps() -> dict[str, str]:
    """Scan /Applications and /System/Applications once for fuzzy app matching."""
    global _INSTALLED_APPS_CACHE
    if _INSTALLED_APPS_CACHE is not None:
        return _INSTALLED_APPS_CACHE
    apps: dict[str, str] = {}
    for folder in ("/Applications", "/System/Applications", os.path.expanduser("~/Applications")):
        p = Path(folder)
        if not p.exists():
            continue
        for item in p.iterdir():
            if item.suffix == ".app":
                apps[item.stem.lower()] = item.stem
    _INSTALLED_APPS_CACHE = apps
    return apps


def _resolve_app_name(app_name: str) -> str:
    cleaned = app_name.strip().strip('"').strip("'")
    if cleaned.lower().endswith(".app"):
        cleaned = cleaned[:-4]
    elif cleaned.lower().endswith(" app"):
        cleaned = cleaned[:-4].strip()

    key = cleaned.lower()
    if key in APP_NAME_ALIASES:
        return APP_NAME_ALIASES[key]

    installed = _get_installed_apps()
    if key in installed:
        return installed[key]

    matches = difflib.get_close_matches(key, installed.keys(), n=1, cutoff=0.72)
    if matches:
        return installed[matches[0]]

    return cleaned


_ORIG_SUBPROCESS_RUN = subprocess.run
_ACTIVE_SUBPROCESS_LOCK = threading.Lock()
_ACTIVE_SUBPROCESSES: set[subprocess.Popen[Any]] = set()


def register_active_subprocess(proc: subprocess.Popen[Any]) -> None:
    """Register an in-flight child process so cancel/barge-in can abort it immediately."""
    with _ACTIVE_SUBPROCESS_LOCK:
        _ACTIVE_SUBPROCESSES.add(proc)


def unregister_active_subprocess(proc: subprocess.Popen[Any]) -> None:
    """Remove a completed or terminated child process from the active registry."""
    with _ACTIVE_SUBPROCESS_LOCK:
        _ACTIVE_SUBPROCESSES.discard(proc)


def active_subprocess_count() -> int:
    """Return the number of currently tracked active child processes."""
    with _ACTIVE_SUBPROCESS_LOCK:
        return sum(1 for p in _ACTIVE_SUBPROCESSES if p.poll() is None)


def _terminate_popen(proc: subprocess.Popen[Any] | None, wait_timeout: float = 0.25) -> None:
    """Terminate a Popen child process promptly, escalating to SIGKILL if needed."""
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=wait_timeout)
        except subprocess.TimeoutExpired:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=wait_timeout)
                except Exception:
                    pass
    except Exception:
        pass


def cancel_active_subprocesses() -> int:
    """Terminate all tracked running child processes. Returns count of processes signaled."""
    with _ACTIVE_SUBPROCESS_LOCK:
        procs = list(_ACTIVE_SUBPROCESSES)
        _ACTIVE_SUBPROCESSES.clear()
    cancelled = 0
    for proc in procs:
        try:
            running = proc.poll() is None
        except Exception:
            running = False
        if running:
            cancelled += 1
        _terminate_popen(proc)
    return cancelled


def run_tracked_subprocess(
    args: list[str],
    *,
    timeout: int | float = 15,
    text: bool = True,
    input_data: bytes | str | None = None,
    subprocess_mod: Any = subprocess,
) -> tuple[int, str | bytes, str | bytes]:
    """Run a subprocess with shell=False and live cancellation tracking."""
    if getattr(subprocess_mod, "run", _ORIG_SUBPROCESS_RUN) is not _ORIG_SUBPROCESS_RUN:
        res = subprocess_mod.run(
            args,
            shell=False,
            input=input_data,
            capture_output=True,
            text=text,
            timeout=timeout,
        )
        return int(res.returncode), res.stdout, res.stderr

    proc = subprocess_mod.Popen(
        args,
        shell=False,
        stdin=subprocess.PIPE if input_data is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=text,
    )
    register_active_subprocess(proc)
    try:
        out, err = proc.communicate(input=input_data, timeout=timeout)
        return int(proc.returncode or 0), out, err
    except BaseException:
        _terminate_popen(proc)
        raise
    finally:
        unregister_active_subprocess(proc)


async def aexec_tracked(
    args: list[str],
    *,
    timeout: int | float = 15,
    text: bool = True,
    input_data: bytes | str | None = None,
    subprocess_mod: Any = subprocess,
) -> tuple[int, str | bytes, str | bytes]:
    """Async counterpart to run_tracked_subprocess that aborts child PIDs on CancelledError."""
    if getattr(subprocess_mod, "run", _ORIG_SUBPROCESS_RUN) is not _ORIG_SUBPROCESS_RUN:
        return await asyncio.to_thread(
            run_tracked_subprocess,
            args,
            timeout=timeout,
            text=text,
            input_data=input_data,
            subprocess_mod=subprocess_mod,
        )

    proc = subprocess_mod.Popen(
        args,
        shell=False,
        stdin=subprocess.PIPE if input_data is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=text,
    )
    register_active_subprocess(proc)
    try:
        out, err = await asyncio.to_thread(proc.communicate, input_data, timeout)
        return int(proc.returncode or 0), out, err
    except BaseException:
        _terminate_popen(proc)
        raise
    finally:
        unregister_active_subprocess(proc)


def _osascript(script: str, timeout: int = 15) -> str:
    """Run an AppleScript and return stdout (or stderr on error)."""
    _, out, err = run_tracked_subprocess(["osascript", "-e", script], timeout=timeout, subprocess_mod=subprocess)
    return (str(out or "") or str(err or "")).strip()


def _exec(args: list[str], timeout: int = 15) -> tuple[int, str]:
    """Run a subprocess safely without a shell interpreter (shell=False)."""
    code, out, err = run_tracked_subprocess(args, timeout=timeout, subprocess_mod=subprocess)
    text_out = (str(out or "") or str(err or "")).strip()
    return code, text_out


async def _aosascript(script: str, timeout: int = 15) -> str:
    _, out, err = await aexec_tracked(["osascript", "-e", script], timeout=timeout, subprocess_mod=subprocess)
    return (str(out or "") or str(err or "")).strip()


async def _aexec(args: list[str], timeout: int = 15) -> tuple[int, str]:
    code, out, err = await aexec_tracked(args, timeout=timeout, subprocess_mod=subprocess)
    text_out = (str(out or "") or str(err or "")).strip()
    return code, text_out


def _has_osascript_error(out: str) -> bool:
    low = (out or "").lower()
    return any(tok in low for tok in ("error", "can't get", "can’t get", "not authorized", "not allowed"))


def _get_running_app_names() -> set[str]:
    """Return lowercase localized and bundle names of active macOS applications."""
    names: set[str] = set()
    try:
        import AppKit

        ws = AppKit.NSWorkspace.sharedWorkspace()
        for app in ws.runningApplications():
            if hasattr(app, "isTerminated") and app.isTerminated():
                continue
            loc = str(app.localizedName() or "").strip()
            if loc:
                names.add(loc.lower())
            bundle_url = app.bundleURL() if hasattr(app, "bundleURL") else None
            if bundle_url is not None:
                path_str = str(bundle_url.path() or "")
                if path_str:
                    stem = Path(path_str).stem
                    if stem:
                        names.add(stem.lower())
    except Exception:
        pass
    return names


async def is_app_running(app_name: str) -> bool:
    """Verify whether a macOS application process is currently running."""
    raw = str(app_name or "").strip()
    if not raw:
        return False
    target = _resolve_app_name(raw)
    running = await asyncio.to_thread(_get_running_app_names)
    return target.lower() in running or raw.lower() in running


# ── Individual actions ───────────────────────────────────────────

@action("open_app", risk="safe", idempotent=True)
async def open_app(app_name: str = "", **_) -> str:
    """Open a macOS application by name."""
    if not app_name:
        return "No app name provided."
    target = _resolve_app_name(app_name)
    code, out = await _aexec(["open", "-a", target])
    if code != 0:
        asc_out = await _aosascript(f'tell application "{_as_quote(target)}" to activate')
        if _has_osascript_error(asc_out):
            return f"I couldn't find an app named {target}."
    return f"Opened {target}."


@verifier("open_app")
async def verify_open_app(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify that the target macOS application is running after open_app."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    app_name = str(params.get("app_name", "")).strip()
    if not app_name:
        return VerificationResult(verified=False, detail="No app name provided.", retryable=False)
    target = _resolve_app_name(app_name)
    if await is_app_running(target):
        return VerificationResult(verified=True, detail=f"Verified {target} is running.")
    return VerificationResult(
        verified=False,
        detail=f"{target} is not running after open_app.",
        retryable=True,
    )


@action("close_app", risk="sensitive", idempotent=False)
async def close_app(app_name: str = "", **_) -> str:
    """Gracefully quit a macOS application by name."""
    if not app_name:
        return "No app name provided."
    target = _resolve_app_name(app_name)
    out = await _aosascript(f'tell application "{_as_quote(target)}" to quit')
    if _has_osascript_error(out):
        return f"Could not close {target}: {out}"
    return f"Closed {target}."


@verifier("close_app")
async def verify_close_app(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify that the target application is no longer running after close_app."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    app_name = str(params.get("app_name", "")).strip()
    if not app_name:
        return VerificationResult(verified=False, detail="No app name provided.", retryable=False)
    target = _resolve_app_name(app_name)
    if await is_app_running(target):
        return VerificationResult(
            verified=False,
            detail=f"{target} is still running after close_app.",
            retryable=False,
        )
    return VerificationResult(verified=True, detail=f"Verified {target} closed.")


@action("open_url", idempotent=False)
async def open_url(url: str = "", browser: str = "", **_) -> str:
    """Open a URL in the specified or default browser."""
    if not url:
        return "No URL provided."
    target_url = url.strip()
    if not re.match(r"^https?://", target_url, re.I):
        target_url = f"https://{target_url}"

    args = ["open"]
    if browser:
        args.extend(["-a", _resolve_app_name(browser)])
    args.append(target_url)

    code, out = await _aexec(args)
    if code != 0:
        return f"Failed to open URL {target_url}: {out}"
    via = f" in {_resolve_app_name(browser)}" if browser else ""
    return f"Opened {target_url}{via}."


@verifier("open_url")
async def verify_open_url(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify open_url succeeded and browser is running if specified."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    browser = str(params.get("browser", "")).strip()
    if browser:
        target = _resolve_app_name(browser)
        if not await is_app_running(target):
            return VerificationResult(
                verified=False,
                detail=f"{target} is not running after open_url.",
                retryable=False,
            )
    return VerificationResult(verified=True, detail=result or "URL opened.")


@action("web_search", idempotent=False)
async def web_search(
    query: str = "",
    engine: str = "google",
    browser: str = "",
    **_,
) -> str:
    """Open a real web search in the browser."""
    q = query.strip()
    if not q:
        return "No search query provided."
    template = SEARCH_ENGINE_URLS.get(engine.lower(), SEARCH_ENGINE_URLS["google"])
    url = template.format(q=urllib.parse.quote_plus(q))

    args = ["open"]
    if browser:
        args.extend(["-a", _resolve_app_name(browser)])
    args.append(url)

    code, out = await _aexec(args)
    if code != 0:
        return f"Web search failed: {out}"
    via = f" in {_resolve_app_name(browser)}" if browser else ""
    return f"Searching {engine} for {q}{via}."


@verifier("web_search")
async def verify_web_search(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify web_search succeeded and target browser is running if specified."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    browser = str(params.get("browser", "")).strip()
    if browser:
        target = _resolve_app_name(browser)
        if not await is_app_running(target):
            return VerificationResult(
                verified=False,
                detail=f"{target} is not running after web_search.",
                retryable=False,
            )
    return VerificationResult(verified=True, detail=result or "Search opened.")


@action("run_shell", risk="sensitive")
async def run_shell(command: str = "", allow_shell: bool = False, **_) -> str:
    """Execute only strictly validated read-only commands without a shell interpreter."""
    risk, argv, reason = inspect_shell_command(command, allow_shell=allow_shell)
    if risk == "blocked" or not argv:
        return f"Blocked: {reason}"
    _, out = await _aexec(argv, timeout=15)
    return out or "Command executed."


@action("set_volume", idempotent=False)
async def set_volume(level: int | str = 50, **_) -> str:
    """Set Mac volume (0-100), relative (+15/-15), or mute/unmute."""
    level_str = str(level).strip().lower()
    if level_str == "mute":
        out = await _aosascript("set volume with output muted")
        if _has_osascript_error(out):
            return f"Could not mute volume: {out}"
        return "Volume muted."
    if level_str == "unmute":
        out = await _aosascript("set volume without output muted")
        if _has_osascript_error(out):
            return f"Could not unmute volume: {out}"
        return "Volume unmuted."

    if level_str.startswith(("+", "-")):
        current_str = await _aosascript("output volume of (get volume settings)")
        try:
            current = int(current_str)
        except ValueError:
            current = 50
        delta = int(level_str)
        vol = max(0, min(100, current + delta))
    else:
        digits = re.sub(r"[^\d]", "", level_str)
        vol = max(0, min(100, int(digits))) if digits else 50

    out = await _aosascript(f"set volume output volume {vol}")
    if _has_osascript_error(out):
        return f"Could not set volume: {out}"
    return f"Volume set to {vol}%."


@verifier("set_volume")
async def verify_set_volume(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify macOS output volume or mute state matches requested action."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    settings = await _aosascript("get volume settings")
    low = (settings or "").lower()
    if not low or _has_osascript_error(settings):
        return VerificationResult(
            verified=False,
            detail=f"Could not verify volume settings: {settings or 'empty response'}.",
            retryable=False,
        )
    if result == "Volume muted.":
        ok = "output muted:true" in low
        return VerificationResult(
            verified=ok,
            detail="Verified output muted." if ok else f"Volume is not muted ({settings}).",
            retryable=False,
        )
    if result == "Volume unmuted.":
        ok = "output muted:false" in low
        return VerificationResult(
            verified=ok,
            detail="Verified output unmuted." if ok else f"Volume remained muted ({settings}).",
            retryable=False,
        )
    m_res = re.search(r"(\d+)%", result)
    m_set = re.search(r"output volume:\s*(\d+)", low)
    if m_res and m_set:
        expected = int(m_res.group(1))
        actual = int(m_set.group(1))
        ok = abs(actual - expected) <= 3
        return VerificationResult(
            verified=ok,
            detail=f"Verified volume at {actual}%." if ok else f"Volume is {actual}%, expected {expected}%.",
            retryable=False,
        )
    return VerificationResult(verified=False, detail=f"Could not parse volume state: {settings}", retryable=False)


@action("toggle_dark_mode", idempotent=False)
async def toggle_dark_mode(mode: str | bool = "toggle", **_) -> str:
    """Toggle or explicitly set macOS dark/light mode."""
    if isinstance(mode, bool):
        target = "dark" if mode else "light"
    else:
        target = str(mode).lower().strip()
        if target in ("true", "on"):
            target = "dark"
        elif target in ("false", "off"):
            target = "light"

    if target == "dark":
        out = await _aosascript('tell application "System Events" to tell appearance preferences to set dark mode to true')
        if _has_osascript_error(out):
            return f"Could not switch to dark mode: {out}"
        return "Switched to dark mode."
    if target == "light":
        out = await _aosascript('tell application "System Events" to tell appearance preferences to set dark mode to false')
        if _has_osascript_error(out):
            return f"Could not switch to light mode: {out}"
        return "Switched to light mode."

    current = await _aosascript(
        'tell application "System Events" to tell appearance preferences\n'
        'set dark mode to not dark mode\n'
        'return dark mode\n'
        'end tell'
    )
    if _has_osascript_error(current):
        return f"Could not toggle dark mode: {current}"
    state = "dark" if current.strip().lower() == "true" else "light"
    return f"Switched to {state} mode."


@verifier("toggle_dark_mode")
async def verify_toggle_dark_mode(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify macOS appearance preference reflects the resulting light/dark state."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    current = await _aosascript('tell application "System Events" to get dark mode of appearance preferences')
    val = (current or "").strip().lower()
    if _has_osascript_error(current) or val not in ("true", "false"):
        return VerificationResult(
            verified=False,
            detail=f"Could not verify appearance mode: {current or 'empty response'}.",
            retryable=False,
        )
    expected_dark = "dark mode" in result.lower()
    ok = (val == "true") == expected_dark
    actual_label = "dark" if val == "true" else "light"
    return VerificationResult(
        verified=ok,
        detail=f"Verified {actual_label} mode." if ok else f"Appearance mode is {actual_label}, expected {result}",
        retryable=False,
    )


@action("take_screenshot", idempotent=False)
async def take_screenshot(region: str = "full", **_) -> str:
    """Take a screenshot (full, selection, or window)."""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.expanduser(f"~/Desktop/screenshot_{ts}.png")

    args = ["screencapture"]
    if region == "selection":
        args.append("-i")
    elif region == "window":
        args.append("-w")
    args.append(path)

    code, out = await _aexec(args, timeout=30)
    if code != 0:
        return f"Screenshot failed: {out}"
    return f"Screenshot saved to Desktop as screenshot_{ts}.png."


@verifier("take_screenshot")
async def verify_take_screenshot(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify the screenshot file exists and is non-empty on Desktop."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    m = re.search(r"(screenshot_[\w.-]+\.png)", result or "")
    if not m:
        return VerificationResult(verified=False, detail="Screenshot filename missing in result.", retryable=False)
    shot_path = Path(os.path.expanduser(f"~/Desktop/{m.group(1)}"))
    if shot_path.is_file() and shot_path.stat().st_size > 0:
        return VerificationResult(verified=True, detail=f"Verified screenshot saved at {shot_path}.")
    return VerificationResult(
        verified=False,
        detail=f"Screenshot file {shot_path} was not created or is empty.",
        retryable=False,
    )


@action("control_music", idempotent=False)
async def control_music(command: str = "playpause", app: str = "Music", **_) -> str:
    """Control Apple Music / Spotify."""
    cmd = str(command).lower().strip()
    target_app = _resolve_app_name(app)

    action_map = {
        "play": "play",
        "resume": "play",
        "pause": "pause",
        "stop": "pause",
        "playpause": "playpause",
        "toggle": "playpause",
        "next": "next track",
        "skip": "next track",
        "previous": "previous track",
        "prev": "previous track",
        "back": "previous track",
    }

    apple_cmd = action_map.get(cmd, "playpause")
    info = await _aosascript(
        f'tell application "{_as_quote(target_app)}"\n'
        f'  {apple_cmd}\n'
        f'  try\n'
        f'    return (name of current track) & " by " & (artist of current track)\n'
        f'  on error\n'
        f'    return ""\n'
        f'  end try\n'
        f'end tell'
    )
    if _has_osascript_error(info):
        return f"Could not control {target_app}: {info}"
    if info:
        return f"{apple_cmd.title()}. Now: {info}."
    return f"Music: {apple_cmd}."


@action("file_search")
async def file_search(query: str = "", path: str = "~", **_) -> str:
    """Search for files using mdfind (Spotlight)."""
    q = query.strip()
    if not q:
        return "No search query provided."
    search_dir = os.path.expanduser(path)
    code, out = await _aexec(["mdfind", "-onlyin", search_dir, "-name", q])
    if code != 0 or not out:
        code, out = await _aexec(["mdfind", "-onlyin", search_dir, q])
    if out:
        lines = out.splitlines()[:8]
        return "Found:\n" + "\n".join(lines)
    return f"No files found matching '{q}'."


@action("clipboard_ops", idempotent=False)
async def clipboard_ops(operation: str = "read", text: str = "", **_) -> str:
    """Read or write the clipboard."""
    if operation == "read":
        _, content = await _aexec(["pbpaste"])
        if not content:
            return "Clipboard is empty."
        return f"Clipboard contains: {content[:200]}"
    if operation == "write" and text:
        code, _, err = await aexec_tracked(
            ["pbcopy"],
            timeout=5,
            text=False,
            input_data=text.encode(),
            subprocess_mod=subprocess,
        )
        if code != 0:
            err_s = err.decode(errors="replace").strip() if isinstance(err, bytes) else str(err).strip()
            return f"Could not write clipboard: {err_s}"
        return f"Copied to clipboard: {text[:100]}"
    return "Invalid clipboard operation."


@verifier("clipboard_ops")
async def verify_clipboard_ops(params: dict[str, Any], result: str) -> VerificationResult:
    """Verify clipboard contents after clipboard write operations."""
    if is_action_error_result(result):
        return VerificationResult(verified=False, detail=result, retryable=False)
    if str(params.get("operation", "read")) == "write":
        expected = str(params.get("text", ""))
        code, content = await _aexec(["pbpaste"])
        if code != 0 or content != expected:
            return VerificationResult(
                verified=False,
                detail="Clipboard contents did not match written text.",
                retryable=False,
            )
        return VerificationResult(verified=True, detail="Verified clipboard write.")
    return VerificationResult(verified=True, detail=result or "Clipboard read.")


@action("type_text", idempotent=False)
async def type_text(text: str = "", **_) -> str:
    """Explicitly type text into the currently focused field via System Events."""
    if not text:
        return "No text provided to type."
    escaped = _as_quote(text)
    out = await _aosascript(f'tell application "System Events" to keystroke "{escaped}"')
    if _has_osascript_error(out):
        return f"Could not type text: {out}"
    return f"Typed: {text[:80]}"


_WINDOW_CMD_SCRIPTS: dict[str, tuple[str, str]] = {
    "minimize": ('tell application "System Events" to keystroke "m" using command down', "Window minimized."),
    "close": ('tell application "System Events" to keystroke "w" using command down', "Window closed."),
    "close_window": ('tell application "System Events" to keystroke "w" using command down', "Window closed."),
    "hide": ('tell application "System Events" to keystroke "h" using command down', "App hidden."),
    "new_tab": ('tell application "System Events" to keystroke "t" using command down', "Opened a new tab."),
    "reload": ('tell application "System Events" to keystroke "r" using command down', "Reloaded page."),
    "save": ('tell application "System Events" to keystroke "s" using command down', "Saved document."),
    "save_document": ('tell application "System Events" to keystroke "s" using command down', "Saved document."),
    "fullscreen": (
        'tell application "System Events" to keystroke "f" using {control down, command down}',
        "Toggled fullscreen.",
    ),
    "maximize": (
        'tell application "System Events" to tell (first process whose frontmost is true) '
        'to click (first button of front window whose subrole is "AXZoomButton")',
        "Window maximized.",
    ),
}


@action("window_control", idempotent=False)
async def window_control(command: str = "minimize", **_) -> str:
    """Control the frontmost window (minimize, maximize, fullscreen, close, hide, new_tab, reload, save_document)."""
    cmd = str(command).lower().strip()
    spec = _WINDOW_CMD_SCRIPTS.get(cmd)
    if not spec:
        return f"Unknown window command: {cmd}"
    script, success_msg = spec
    out = await _aosascript(script)
    if _has_osascript_error(out):
        return f"Could not execute window command '{cmd}': {out}"
    return success_msg


@action("system_info")
async def system_info(topic: str = "time", **_) -> str:
    """Return instant local Mac system info (time, date, battery, disk, wifi)."""
    t = str(topic).lower().strip()
    now = datetime.datetime.now()
    if t == "time":
        return f"It is {now.strftime('%I:%M %p').lstrip('0')}."
    if t == "date":
        return f"Today is {now.strftime('%A, %B %d, %Y')}."
    if t == "battery":
        _, out = await _aexec(["pmset", "-g", "batt"])
        m = re.search(r"(\d+%);\s*([^;]+);", out)
        if m:
            return f"Battery is at {m.group(1)}, {m.group(2).strip()}."
        return out or "Battery status unavailable."
    if t == "disk":
        _, out = await _aexec(["df", "-h", "/"])
        lines = out.splitlines()
        if len(lines) >= 2:
            parts = lines[1].split()
            if len(parts) >= 5:
                return f"Disk usage: {parts[2]} used of {parts[1]}, {parts[3]} available ({parts[4]})."
        return out
    if t == "wifi":
        _, out = await _aexec(["networksetup", "-getairportnetwork", "en0"])
        return out
    return f"It is {now.strftime('%I:%M %p on %A, %B %d')}."


@action("notification", idempotent=False)
async def notification(
    title: str = "Friday",
    message: str = "",
    sound: str = "default",
    **_,
) -> str:
    """Show a macOS notification."""
    if not message:
        return "No notification message provided."
    safe_msg = _as_quote(message)
    safe_title = _as_quote(title)
    safe_sound = _as_quote(sound)
    sound_part = f'sound name "{safe_sound}"' if sound != "none" else ""
    out = await _aosascript(
        f'display notification "{safe_msg}" with title "{safe_title}" {sound_part}'
    )
    if _has_osascript_error(out):
        return f"Could not send notification: {out}"
    return f"Notification sent: {message}"


@action("timer_alarm")
async def timer_alarm(seconds: int = 0, label: str = "Timer", **_) -> str:
    """Set a countdown timer with notification."""
    if int(seconds) <= 0:
        return "Timer needs a positive number of seconds."

    safe_label = _as_quote(label)

    async def _timer():
        await asyncio.sleep(int(seconds))
        await _aosascript(
            f'display notification "{safe_label} is done!" '
            f'with title "Friday Timer" sound name "Glass"'
        )
        await _aexec(["say", f"Timer {label} is done"])

    asyncio.create_task(_timer())
    mins, secs = divmod(int(seconds), 60)
    hrs, mins = divmod(mins, 60)
    parts = []
    if hrs:
        parts.append(f"{hrs}h")
    if mins:
        parts.append(f"{mins}m")
    if secs or not parts:
        parts.append(f"{secs}s")
    return f"Timer set: {label} for {' '.join(parts)}."


def list_actions() -> list[str]:
    """Return all registered action names."""
    return list(_ACTIONS.keys())
