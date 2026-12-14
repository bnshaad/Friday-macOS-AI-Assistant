"""Automated tests for Milestone 3: cancellation hardening across TTS, streaming, subprocesses, and multi-step plans."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import actions.mac_actions as mac_actions
from actions.mac_actions import VerificationResult, active_subprocess_count, aexec_tracked, cancel_active_subprocesses
from engines.ollama_engine import OllamaEngine
from engines.openclaw_engine import OpenClawEngine
from stt_bridge import Transcription
from tts_output import MacTTS
from voxpilot import Friday


class _DummySTT:
    def __init__(self) -> None:
        self.reset_calls = 0
        self.muted_values: list[bool] = []

    def stream(self):
        return iter(())

    def stop(self) -> None:
        pass

    def reset_listening(self) -> None:
        self.reset_calls += 1

    def set_muted(self, muted: bool) -> None:
        self.muted_values.append(muted)


class _DummyTTS:
    def __init__(self) -> None:
        self.is_playing = False
        self.last_speech_end = 0.0
        self.recent_spoken_text = ""
        self.engine = "disabled"
        self.earcons = False
        self.kokoro_config: dict[str, str] = {}
        self.stop_calls = 0

    def stop(self) -> None:
        self.stop_calls += 1
        self.is_playing = False

    async def speak(self, _text: str) -> None:
        pass

    async def speak_stream(self, _it, enabled: bool = True) -> str:
        return ""

    async def play_earcon(self, _kind: str = "done") -> None:
        pass


class _BlockingFakePopen:
    """Minimal Popen double whose wait() blocks until terminate() or kill() is called."""

    def __init__(self, args: list[str], started_ev: threading.Event | None = None) -> None:
        self.args = list(args)
        self._done = threading.Event()
        self.terminated = False
        self.killed = False
        self.returncode: int | None = None
        if started_ev is not None:
            started_ev.set()

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -signal.SIGTERM
        self._done.set()

    def kill(self) -> None:
        self.killed = True
        self.returncode = -signal.SIGKILL
        self._done.set()

    def wait(self, timeout: float | None = None) -> int:
        if not self._done.wait(timeout=timeout):
            raise subprocess.TimeoutExpired(self.args, timeout or 0)
        return self.returncode if self.returncode is not None else 0


def _make_pilot(tmp_dir: Path) -> Friday:
    cfg_file = tmp_dir / "settings.yaml"
    cfg_file.write_text(
        """
privacy:
  local_only: true
  require_cloud_consent: true
safety:
  allow_shell: false
  confirm_actions:
    - close_app
    - close_window
    - empty_trash
ai:
  default_engine: qwen_local
  engines:
    qwen_local:
      type: ollama
      model: qwen3.5:4b
stt:
  engine: clipboard
tts:
  engine: disabled
memory:
  db_path: ./memory.db
logging:
  file: ./test.log
  history_file: ./hist.jsonl
""",
        encoding="utf-8",
    )
    sys.modules["voxpilot"].DATA_DIR = tmp_dir
    pilot = Friday(config_path=str(cfg_file), manage_hush=False)
    pilot.stt = _DummySTT()
    pilot.tts = _DummyTTS()
    return pilot


class TestTTSCancellation(unittest.IsolatedAsyncioTestCase):
    async def test_tts_stop_terminates_active_process_and_skips_trailing_sentences(self) -> None:
        tts = MacTTS(engine="macos_say", earcons=False)
        spawned: list[_BlockingFakePopen] = []
        started = threading.Event()

        def _fake_popen(args, **_kwargs):
            p = _BlockingFakePopen(args, started_ev=started)
            spawned.append(p)
            return p

        with patch("tts_output.subprocess.Popen", side_effect=_fake_popen):
            task = asyncio.create_task(tts.speak("First sentence. Second sentence should never play."))
            await asyncio.to_thread(started.wait, 2.0)
            self.assertTrue(tts.is_playing)
            tts.stop()
            await asyncio.wait_for(task, timeout=2.0)

        self.assertEqual(len(spawned), 1)
        self.assertTrue(spawned[0].terminated)
        self.assertFalse(tts.is_playing)
        self.assertIsNone(tts._process)

    async def test_tts_cancel_mid_speak_stream_terminates_audio_and_closes_generator(self) -> None:
        tts = MacTTS(engine="macos_say", earcons=False)
        spawned: list[_BlockingFakePopen] = []
        started = threading.Event()
        gen_closed = False

        async def _slow_chunks():
            nonlocal gen_closed
            try:
                yield "Sentence one completes here. "
                await asyncio.sleep(5.0)
                yield "Sentence two never runs."
            finally:
                gen_closed = True

        def _fake_popen(args, **_kwargs):
            p = _BlockingFakePopen(args, started_ev=started)
            spawned.append(p)
            return p

        with patch("tts_output.subprocess.Popen", side_effect=_fake_popen):
            task = asyncio.create_task(tts.speak_stream(_slow_chunks(), enabled=True))
            await asyncio.to_thread(started.wait, 2.0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=2.0)

        self.assertEqual(len(spawned), 1)
        self.assertTrue(spawned[0].terminated)
        self.assertTrue(gen_closed)
        self.assertFalse(tts.is_playing)
        self.assertIsNone(tts._process)


class TestEngineCancellation(unittest.IsolatedAsyncioTestCase):
    async def test_openclaw_cancelled_kills_subprocess_and_reraises(self) -> None:
        engine = OpenClawEngine({})
        proc_started = asyncio.Event()
        never_finish = asyncio.Event()

        proc = MagicMock()
        proc.returncode = None

        async def _communicate():
            proc_started.set()
            await never_finish.wait()
            return b"", b""

        def _kill():
            proc.returncode = -signal.SIGKILL

        proc.communicate = _communicate
        proc.kill = MagicMock(side_effect=_kill)
        proc.wait = AsyncMock(return_value=-signal.SIGKILL)

        with patch("engines.openclaw_engine.asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)):
            task = asyncio.create_task(engine.generate("run task"))
            await asyncio.wait_for(proc_started.wait(), timeout=2.0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=2.0)

        proc.kill.assert_called_once()
        proc.wait.assert_awaited_once()

    async def test_ollama_stream_cancellation_closes_http_response_context(self) -> None:
        engine = OllamaEngine({"base_url": "http://localhost:11434", "model": "qwen3.5:4b"})
        first_token_seen = asyncio.Event()
        exited = asyncio.Event()

        class _FakeContent:
            def __aiter__(self):
                return self._gen()

            async def _gen(self):
                yield b'{"message": {"content": "Hello "}, "done": false}\n'
                await asyncio.sleep(5.0)
                yield b'{"message": {"content": "world"}, "done": true}\n'

        class _FakeResponse:
            def __init__(self) -> None:
                self.content = _FakeContent()

            async def __aenter__(self):
                return self

            async def __aexit__(self, _exc_type, _exc, _tb):
                exited.set()
                return False

        fake_session = MagicMock()
        fake_session.post = MagicMock(return_value=_FakeResponse())

        tokens: list[str] = []

        async def _consume() -> None:
            async for tok in engine.generate_stream("hello"):
                tokens.append(tok)
                first_token_seen.set()

        with patch.object(engine, "_get_session", return_value=fake_session):
            task = asyncio.create_task(_consume())
            await asyncio.wait_for(first_token_seen.wait(), timeout=2.0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=2.0)

        self.assertEqual(tokens, ["Hello "])
        self.assertTrue(exited.is_set())


class TestTrackedSubprocessCancellation(unittest.IsolatedAsyncioTestCase):
    async def test_aexec_tracked_kills_real_child_process_on_cancel_and_clears_registry(self) -> None:
        self.assertEqual(active_subprocess_count(), 0)
        task = asyncio.create_task(aexec_tracked(["/bin/sleep", "30"], timeout=30))

        # Wait briefly until real sleep child registers
        pid = None
        for _ in range(50):
            if active_subprocess_count() >= 1:
                with mac_actions._ACTIVE_SUBPROCESS_LOCK:
                    pid = next(iter(mac_actions._ACTIVE_SUBPROCESSES)).pid
                break
            await asyncio.sleep(0.02)

        self.assertIsNotNone(pid)
        signalled = cancel_active_subprocesses()
        self.assertGreaterEqual(signalled, 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)

        self.assertEqual(active_subprocess_count(), 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)  # type: ignore[arg-type]


class TestVoxPilotCancellationHardening(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.orig_data_dir = sys.modules["voxpilot"].DATA_DIR
        self.pilot = _make_pilot(self.tmp_dir)

    def tearDown(self) -> None:
        sys.modules["voxpilot"].DATA_DIR = self.orig_data_dir
        self._tmp.cleanup()

    async def test_mid_plan_cancel_prevents_trailing_steps_and_reports_already_dispatched_os_op(self) -> None:
        ran: list[str] = []
        step2_started = asyncio.Event()

        async def _fake_step(act: str, params: dict) -> str:
            ran.append(act)
            if act == "set_volume":
                step2_started.set()
                await asyncio.sleep(5.0)
            return "Opened Safari."

        async def _fake_verify(act: str, params: dict, res: str) -> VerificationResult:
            return VerificationResult(verified=True, detail="ok")

        with (
            patch.object(self.pilot, "_run_action_step", side_effect=_fake_step),
            patch("voxpilot.verify_action_outcome", side_effect=_fake_verify),
            patch("voxpilot.get_active_app_context", return_value={"app": "", "window": ""}),
        ):
            cmd_task = asyncio.create_task(
                self.pilot.process_voice_input(
                    Transcription(text="open safari and set volume to 35 and open settings", source="test")
                )
            )
            self.pilot._active_cmd_task = cmd_task
            await asyncio.wait_for(step2_started.wait(), timeout=2.0)
            await asyncio.wait_for(self.pilot.cancel_active_task(), timeout=2.0)

        self.assertTrue(cmd_task.cancelled())
        self.assertEqual(ran, ["open_app", "set_volume"])
        snap = self.pilot.tracker.snapshot()
        self.assertEqual(snap["overall_state"], "idle")
        self.assertIn("open_app", snap["output"])
        self.assertIn("dispatched", snap["output"])
        self.assertEqual([s["status"] for s in snap["action_steps"]], ["done", "error", "error"])
        self.assertIn("already dispatched", snap["action_steps"][1]["result"])
        self.assertEqual(snap["action_steps"][2]["result"], "Cancelled.")
        stages = {st["id"]: st["status"] for st in snap["stages"]}
        self.assertNotIn("active", {stages["route"], stages["actions"], stages["tts"]})
        self.assertEqual(stages["actions"], "error")

    async def test_reset_listening_and_smart_pause_clear_active_task_without_stuck_states(self) -> None:
        entered = asyncio.Event()
        gate = asyncio.Event()

        async def _slow_route(*_args, **_kwargs):
            entered.set()
            await gate.wait()

        with (
            patch.object(self.pilot.router, "route", side_effect=_slow_route),
            patch("voxpilot.get_active_app_context", return_value={"app": "", "window": ""}),
        ):
            cmd_task = asyncio.create_task(
                self.pilot.process_voice_input(
                    Transcription(
                        text="create a workflow to organize my desktop and archive old files",
                        source="test",
                    )
                )
            )
            self.pilot._active_cmd_task = cmd_task
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            res = await asyncio.wait_for(self.pilot.reset_listening(), timeout=2.0)

        self.assertTrue(res["reset"])
        self.assertTrue(cmd_task.cancelled())
        self.assertEqual(self.pilot.stt.reset_calls, 1)
        snap = self.pilot.tracker.snapshot()
        self.assertEqual(snap["overall_state"], "idle")
        self.assertFalse(snap["paused"])
        self.assertEqual(snap["action_steps"], [])

        # smart_pause while speaking stops speech, pauses mic, and resets tracker to paused
        self.pilot.tts.is_playing = True
        self.pilot.tracker.set_speaking("Speaking test")
        pause_res = await asyncio.wait_for(self.pilot._dashboard_control("smart_pause"), timeout=2.0)
        self.assertTrue(pause_res["paused"])
        self.assertGreaterEqual(self.pilot.tts.stop_calls, 1)
        self.assertTrue(self.pilot.paused)
        self.assertEqual(self.pilot.tracker.snapshot()["overall_state"], "paused")

    def test_menubar_hotkey_cancel_cancels_tts_subprocesses_and_active_task(self) -> None:
        import menubar_app

        stub = SimpleNamespace(
            pilot=self.pilot,
            _run_coro=MagicMock(),
        )
        with (
            patch("menubar_app.cancel_active_subprocesses") as mock_kill_sub,
            patch.object(
                self.pilot,
                "cancel_active_task",
                new=MagicMock(return_value="coro_sentinel"),
            ) as mock_cancel_task,
        ):
            menubar_app.FridayMenuBar._hotkey_cancel(stub)

        self.assertGreaterEqual(self.pilot.tts.stop_calls, 1)
        mock_kill_sub.assert_called_once()
        mock_cancel_task.assert_called_once()
        stub._run_coro.assert_called_once_with("coro_sentinel")

    async def test_streaming_qa_cancel_via_cancel_active_task_resets_tracker_cleanly(self) -> None:
        stream_started = asyncio.Event()
        gen_closed = False

        async def _slow_stream():
            nonlocal gen_closed
            try:
                yield "Part one of the answer. "
                stream_started.set()
                await asyncio.sleep(5.0)
                yield "Never reached."
            finally:
                gen_closed = True

        async def _fake_speak_stream(chunk_iter, enabled: bool = True) -> str:
            try:
                async for _ in chunk_iter:
                    pass
                return ""
            finally:
                aclose = getattr(chunk_iter, "aclose", None)
                if callable(aclose):
                    await aclose()

        with (
            patch.object(self.pilot.router, "route_stream", new=AsyncMock(return_value=("quick_answer", "qwen_local", _slow_stream()))),
            patch.object(self.pilot.tts, "speak_stream", side_effect=_fake_speak_stream),
            patch("voxpilot.get_active_app_context", return_value={"app": "", "window": ""}),
        ):
            cmd_task = asyncio.create_task(
                self.pilot.process_voice_input(Transcription(text="what is quantum entanglement?", source="test"))
            )
            self.pilot._active_cmd_task = cmd_task
            await asyncio.wait_for(stream_started.wait(), timeout=2.0)
            await asyncio.wait_for(self.pilot.cancel_active_task(), timeout=2.0)

        self.assertTrue(cmd_task.cancelled())
        self.assertTrue(gen_closed)
        snap = self.pilot.tracker.snapshot()
        self.assertEqual(snap["overall_state"], "idle")
        stages = {st["id"]: st["status"] for st in snap["stages"]}
        self.assertNotIn("active", {stages["route"], stages["actions"], stages["tts"]})


if __name__ == "__main__":
    unittest.main()
