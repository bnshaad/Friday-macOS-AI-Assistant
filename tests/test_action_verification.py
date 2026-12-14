"""Automated tests for Milestone 1: post-action verification, safe retries, and mid-plan cancellation."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import actions.apple_apps as apple_apps
import actions.mac_actions as mac_actions
import actions.mac_utilities as mac_utilities
import actions.window_tiling as window_tiling
from actions.mac_actions import (
    VerificationResult,
    get_action_retry_limit,
    is_idempotent_action,
    verify_action_outcome,
)
from engines.base import AIResponse, ToolCall
from stt_bridge import Transcription
from voxpilot import Friday


class _DummySTT:
    def stream(self):
        return iter(())

    def stop(self) -> None:
        pass


class _DummyTTS:
    is_playing = False
    last_speech_end = 0.0
    recent_spoken_text = ""
    engine = "disabled"
    earcons = False
    kokoro_config = {}

    def stop(self) -> None:
        pass

    async def speak(self, _text: str) -> None:
        pass

    async def speak_stream(self, _it, enabled: bool = True) -> str:
        return ""

    async def play_earcon(self, _kind: str = "done") -> None:
        pass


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
"""
    )
    pilot = Friday(config_path=str(cfg_file), manage_hush=False)
    pilot.stt = _DummySTT()
    pilot.tts = _DummyTTS()
    return pilot


class TestRetryPolicyClassification(unittest.TestCase):
    def test_distinguishes_safe_idempotent_retries_from_non_idempotent_actions(self) -> None:
        # Safe idempotent transient operations allow at most 1 retry
        for act in ("open_app", "snap_window", "split_windows", "open_folder"):
            self.assertTrue(is_idempotent_action(act), f"{act} should be idempotent")
            self.assertEqual(get_action_retry_limit(act), 1, f"{act} should allow 1 retry")

        # Non-idempotent, sensitive, and destructive actions must NEVER retry
        verify_only_actions = [
            ("add_note", {"title": "Meeting", "body": "Hello"}),
            ("add_reminder", {"title": "Call Alex"}),
            ("draft_mail", {"to": "a@example.com"}),
            ("open_url", {"url": "https://example.com"}),
            ("web_search", {"query": "python"}),
            ("type_text", {"text": "hello"}),
            ("ui_click", {"target": "Submit"}),
            ("ui_fill", {"field": "Email", "text": "a@b.com"}),
            ("control_music", {"command": "next"}),
            ("window_control", {"command": "new_tab"}),
            ("take_screenshot", {"region": "full"}),
            ("cleanup_screenshots", {}),
            ("timer_alarm", {"seconds": 10}),
            ("notification", {"message": "Hi"}),
            ("clipboard_ops", {"operation": "write", "text": "abc"}),
            ("set_volume", {"level": "+15"}),
            ("set_volume", {"level": 40}),
            ("toggle_dark_mode", {"mode": "toggle"}),
            ("toggle_wifi", {"state": "toggle"}),
            ("close_app", {"app_name": "Safari"}),
            ("empty_trash", {}),
            ("eject_drives", {}),
            ("lock_screen", {}),
            ("sleep_display", {}),
        ]
        for act, params in verify_only_actions:
            self.assertFalse(is_idempotent_action(act, params), f"{act}({params}) must not be idempotent")
            self.assertEqual(get_action_retry_limit(act, params), 0, f"{act}({params}) must have 0 retries")


class TestMacActionVerifiers(unittest.IsolatedAsyncioTestCase):
    async def test_open_app_and_close_app_verifiers_use_running_apps(self) -> None:
        with patch("actions.mac_actions._get_running_app_names", return_value={"safari", "visual studio code"}):
            ok_safari = await verify_action_outcome("open_app", {"app_name": "Safari"}, "Opened Safari.")
            self.assertTrue(ok_safari.verified)

            ok_vscode = await verify_action_outcome("open_app", {"app_name": "vscode"}, "Opened Visual Studio Code.")
            self.assertTrue(ok_vscode.verified)

            fail_notes = await verify_action_outcome("open_app", {"app_name": "Notes"}, "Opened Notes.")
            self.assertFalse(fail_notes.verified)
            self.assertTrue(fail_notes.retryable)

            # close_app fails verification when app is still running, and is NOT retryable
            fail_close = await verify_action_outcome("close_app", {"app_name": "Safari"}, "Closed Safari.")
            self.assertFalse(fail_close.verified)
            self.assertFalse(fail_close.retryable)

            ok_close = await verify_action_outcome("close_app", {"app_name": "Notes"}, "Closed Notes.")
            self.assertTrue(ok_close.verified)

    async def test_open_app_permanent_error_is_not_retryable(self) -> None:
        ver = await verify_action_outcome(
            "open_app", {"app_name": "NonExistentApp"}, "I couldn't find an app named NonExistentApp."
        )
        self.assertFalse(ver.verified)
        self.assertFalse(ver.retryable)

    async def test_snap_window_and_split_windows_verifiers(self) -> None:
        bounds = (0.0, 25.0, 1440.0, 875.0)
        with (
            patch("actions.window_tiling._get_screen_bounds", return_value=bounds),
            patch("actions.window_tiling._get_front_window_frame", return_value=("Safari", (0.0, 25.0, 720.0, 875.0))),
        ):
            ok = await verify_action_outcome("snap_window", {"position": "left"}, "Snapped Safari to left.")
            self.assertTrue(ok.verified)

        with (
            patch("actions.window_tiling._get_screen_bounds", return_value=bounds),
            patch("actions.window_tiling._get_front_window_frame", return_value=("Safari", (100.0, 100.0, 500.0, 500.0))),
        ):
            bad = await verify_action_outcome("snap_window", {"position": "left"}, "Snapped Safari to left.")
            self.assertFalse(bad.verified)
            self.assertTrue(bad.retryable)

        with (
            patch("actions.window_tiling._get_screen_bounds", return_value=bounds),
            patch(
                "actions.window_tiling._get_app_window_frame",
                side_effect=[(0.0, 25.0, 720.0, 875.0), (720.0, 25.0, 720.0, 875.0)],
            ),
        ):
            split_ok = await verify_action_outcome(
                "split_windows",
                {"left_app": "Safari", "right_app": "Notes"},
                "Split screen: Safari (left) and Notes (right).",
            )
            self.assertTrue(split_ok.verified)

        with (
            patch("actions.window_tiling._get_screen_bounds", return_value=bounds),
            patch("actions.window_tiling._get_app_window_frame", side_effect=[(0.0, 25.0, 720.0, 875.0), None]),
        ):
            split_bad = await verify_action_outcome(
                "split_windows",
                {"left_app": "Safari", "right_app": "Notes"},
                "Split screen: Safari (left) and Notes (right).",
            )
            self.assertFalse(split_bad.verified)
            self.assertTrue(split_bad.retryable)

    async def test_apple_apps_and_open_folder_verifiers(self) -> None:
        with patch("actions.apple_apps._aosascript", new=AsyncMock(return_value="true")):
            note_ok = await verify_action_outcome(
                "add_note", {"title": "Plan", "body": "Ship Milestone 1"}, "Saved note: Plan."
            )
            self.assertTrue(note_ok.verified)

            rem_ok = await verify_action_outcome(
                "add_reminder", {"title": "Buy milk"}, "Reminder added: Buy milk."
            )
            self.assertTrue(rem_ok.verified)

        with patch("actions.apple_apps._aosascript", new=AsyncMock(return_value="false")):
            note_bad = await verify_action_outcome(
                "add_note", {"title": "Plan", "body": "Ship Milestone 1"}, "Saved note: Plan."
            )
            self.assertFalse(note_bad.verified)
            self.assertFalse(note_bad.retryable)

            rem_bad = await verify_action_outcome(
                "add_reminder", {"title": "Buy milk"}, "Reminder added: Buy milk."
            )
            self.assertFalse(rem_bad.verified)
            self.assertFalse(rem_bad.retryable)

        with tempfile.TemporaryDirectory() as td:
            with patch("actions.mac_utilities._aosascript", new=AsyncMock(return_value="true")):
                folder_ok = await verify_action_outcome("open_folder", {"folder": td}, f"Opened {td}.")
                self.assertTrue(folder_ok.verified)

            with patch("actions.mac_utilities._aosascript", new=AsyncMock(return_value="false")):
                folder_bad = await verify_action_outcome("open_folder", {"folder": td}, f"Opened {td}.")
                self.assertFalse(folder_bad.verified)
                self.assertTrue(folder_bad.retryable)

            missing_folder = await verify_action_outcome(
                "open_folder",
                {"folder": str(Path(td) / "does-not-exist")},
                "Opened missing.",
            )
            self.assertFalse(missing_folder.verified)
            self.assertFalse(missing_folder.retryable)

    async def test_volume_dark_mode_wifi_and_trash_verifiers(self) -> None:
        with patch(
            "actions.mac_actions._aosascript",
            new=AsyncMock(return_value="output volume:40, input volume:50, alert volume:100, output muted:false"),
        ):
            vol_ok = await verify_action_outcome("set_volume", {"level": 40}, "Volume set to 40%.")
            self.assertTrue(vol_ok.verified)
            vol_bad = await verify_action_outcome("set_volume", {"level": 80}, "Volume set to 80%.")
            self.assertFalse(vol_bad.verified)
            self.assertFalse(vol_bad.retryable)

        with patch("actions.mac_actions._aosascript", new=AsyncMock(return_value="true")):
            dm_ok = await verify_action_outcome("toggle_dark_mode", {"mode": "dark"}, "Switched to dark mode.")
            self.assertTrue(dm_ok.verified)
            dm_bad = await verify_action_outcome("toggle_dark_mode", {"mode": "light"}, "Switched to light mode.")
            self.assertFalse(dm_bad.verified)

        with patch(
            "actions.mac_utilities.subprocess.run",
            return_value=SimpleNamespace(returncode=0, stdout="Wi-Fi Power (en0): Off\n", stderr=""),
        ):
            wifi_ok = await verify_action_outcome("toggle_wifi", {"state": "off"}, "Wi-Fi turned off.")
            self.assertTrue(wifi_ok.verified)
            wifi_bad = await verify_action_outcome("toggle_wifi", {"state": "on"}, "Wi-Fi turned on.")
            self.assertFalse(wifi_bad.verified)

        with patch("actions.mac_utilities._aosascript", new=AsyncMock(side_effect=["0", "3"])):
            trash_ok = await verify_action_outcome("empty_trash", {}, "Trash emptied.")
            self.assertTrue(trash_ok.verified)
            trash_bad = await verify_action_outcome("empty_trash", {}, "Trash emptied.")
            self.assertFalse(trash_bad.verified)


class TestVoxPilotExecuteStepsVerification(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.orig_data_dir = sys.modules["voxpilot"].DATA_DIR
        sys.modules["voxpilot"].DATA_DIR = self.tmp_dir
        self.pilot = _make_pilot(self.tmp_dir)

    def tearDown(self) -> None:
        sys.modules["voxpilot"].DATA_DIR = self.orig_data_dir
        self._tmp.cleanup()

    async def test_verified_success_across_real_action_and_verifier(self) -> None:
        steps = [
            {"action": "open_app", "params": {"app_name": "Safari"}},
            {"action": "snap_window", "params": {"position": "left"}},
        ]
        self.pilot.tracker.set_actions_plan(steps)
        with (
            patch("actions.mac_actions._aexec", new=AsyncMock(return_value=(0, ""))) as mock_aexec,
            patch("actions.mac_actions._get_running_app_names", return_value={"safari"}),
            patch("actions.window_tiling._get_screen_bounds", return_value=(0.0, 25.0, 1440.0, 875.0)),
            patch("actions.window_tiling._set_front_window_frame", return_value="Snapped Safari."),
            patch("actions.window_tiling._get_front_window_frame", return_value=("Safari", (0.0, 25.0, 720.0, 875.0))),
        ):
            results, observations = await self.pilot._execute_steps(steps)

        mock_aexec.assert_awaited_once_with(["open", "-a", "Safari"])
        self.assertEqual(results, ["Opened Safari.", "Snapped Safari to left."])
        self.assertEqual([o["verified"] for o in observations], ["true", "true"])
        snap = self.pilot.tracker.snapshot()
        self.assertEqual([s["status"] for s in snap["action_steps"]], ["done", "done"])

    async def test_safe_single_retry_succeeds_on_second_attempt_for_open_app_and_open_folder(self) -> None:
        # 1. open_app fails verification once (not running yet), retries once, succeeds
        steps = [{"action": "open_app", "params": {"app_name": "Safari"}}]
        self.pilot.tracker.set_actions_plan(steps)
        with (
            patch("actions.mac_actions._aexec", new=AsyncMock(return_value=(0, ""))) as mock_aexec,
            patch("actions.mac_actions._get_running_app_names", side_effect=[set(), {"safari"}]),
        ):
            results, obs = await self.pilot._execute_steps(steps)

        self.assertEqual(mock_aexec.await_count, 2)
        self.assertEqual(results, ["Opened Safari."])
        self.assertEqual(obs[0]["verified"], "true")
        self.assertEqual(self.pilot.tracker.snapshot()["action_steps"][0]["status"], "done")

        # 2. open_folder fails Finder check once, retries once, succeeds
        folder = self.tmp_dir / "docs"
        folder.mkdir()
        folder_steps = [{"action": "open_folder", "params": {"folder": str(folder)}}]
        self.pilot.tracker.set_actions_plan(folder_steps)
        with (
            patch(
                "actions.mac_utilities.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout="", stderr=""),
            ) as mock_run,
            patch("actions.mac_utilities._aosascript", new=AsyncMock(side_effect=["false", "true"])),
        ):
            f_res, f_obs = await self.pilot._execute_steps(folder_steps)

        self.assertEqual(mock_run.call_count, 2)
        self.assertEqual(f_res, [f"Opened {folder}."])
        self.assertEqual(f_obs[0]["verified"], "true")

    async def test_safe_retry_capped_at_one_and_reports_verified_failure(self) -> None:
        steps = [
            {"action": "open_app", "params": {"app_name": "Safari"}},
            {"action": "snap_window", "params": {"position": "left"}},
        ]
        self.pilot.tracker.set_actions_plan(steps)
        with (
            patch("actions.mac_actions._aexec", new=AsyncMock(return_value=(0, ""))) as mock_aexec,
            patch("actions.mac_actions._get_running_app_names", return_value=set()),
            patch("actions.window_tiling._set_front_window_frame") as mock_snap,
        ):
            results, obs = await self.pilot._execute_steps(steps)

        # At most 1 retry -> 2 total invocations for open_app
        self.assertEqual(mock_aexec.await_count, 2)
        # Dependent focus-sensitive snap_window must be skipped when open_app failed verification
        mock_snap.assert_not_called()
        self.assertIn("Verification failed for open_app", results[0])
        self.assertIn("Skipped snap_window", results[1])
        self.assertEqual([o["verified"] for o in obs], ["false", "false"])

        snap = self.pilot.tracker.snapshot()
        self.assertEqual([s["status"] for s in snap["action_steps"]], ["error", "error"])
        audit_records = [
            json.loads(line)
            for line in (self.tmp_dir / "logs" / "action_audit.jsonl").read_text().splitlines()
        ]
        self.assertTrue(any(r["outcome"] == "verification_failed" for r in audit_records))

    async def test_non_idempotent_actions_never_retry_when_verification_fails(self) -> None:
        # add_note creates note once, verification fails -> must NOT retry (call_count == 1 creation + 1 check)
        note_steps = [{"action": "add_note", "params": {"title": "Groceries", "body": "Apples"}}]
        self.pilot.tracker.set_actions_plan(note_steps)
        mock_notes_osa = AsyncMock(side_effect=["note id 123", "false"])
        with patch("actions.apple_apps._aosascript", new=mock_notes_osa):
            n_res, n_obs = await self.pilot._execute_steps(note_steps)

        self.assertEqual(mock_notes_osa.await_count, 2)  # 1 make note + 1 verify check (no retry)
        self.assertIn("Verification failed for add_note", n_res[0])
        self.assertEqual(n_obs[0]["verified"], "false")
        self.assertEqual(self.pilot.tracker.snapshot()["action_steps"][0]["status"], "error")

        # add_reminder creates reminder once, verification fails -> must NOT retry
        rem_steps = [{"action": "add_reminder", "params": {"title": "Pay rent"}}]
        self.pilot.tracker.set_actions_plan(rem_steps)
        mock_rem_osa = AsyncMock(side_effect=["reminder id 456", "false"])
        with patch("actions.apple_apps._aosascript", new=mock_rem_osa):
            r_res, r_obs = await self.pilot._execute_steps(rem_steps)

        self.assertEqual(mock_rem_osa.await_count, 2)  # 1 make reminder + 1 verify check (no retry)
        self.assertIn("Verification failed for add_reminder", r_res[0])
        self.assertEqual(r_obs[0]["verified"], "false")

        # open_url fails -> must NOT retry (only 1 open call)
        url_steps = [{"action": "open_url", "params": {"url": "https://example.com"}}]
        self.pilot.tracker.set_actions_plan(url_steps)
        with patch("actions.mac_actions._aexec", new=AsyncMock(return_value=(1, "err"))) as mock_url_exec:
            u_res, u_obs = await self.pilot._execute_steps(url_steps)

        self.assertEqual(mock_url_exec.await_count, 1)
        self.assertIn("Failed to open URL", u_res[0])
        self.assertEqual(u_obs[0]["verified"], "false")

    async def test_process_voice_input_does_not_mask_verified_failure_with_optimistic_prose(self) -> None:
        self.pilot.router.engines["qwen_local"].generate = AsyncMock(
            return_value=AIResponse(
                text="Sure, I added your note!",
                tool_calls=[ToolCall(name="add_note", arguments={"title": "Todo", "body": "Buy coffee"})],
                engine_name="qwen_local",
                model="qwen3.5:4b",
            )
        )
        with patch("actions.apple_apps._aosascript", new=AsyncMock(side_effect=["", "false"])):
            out = await self.pilot.process_voice_input(
                Transcription(text="add a note to buy coffee", source="test")
            )

        self.assertIn("Verification failed for add_note", out)
        self.assertNotIn("Sure, I added your note!", out)
        self.assertEqual(self.pilot.tracker.snapshot()["action_steps"][0]["status"], "error")

    async def test_mid_plan_cancellation_prevents_subsequent_steps_from_running(self) -> None:
        steps = [
            {"action": "open_app", "params": {"app_name": "Safari"}},
            {"action": "set_volume", "params": {"level": 40}},
            {"action": "add_note", "params": {"title": "After", "body": "Should never run"}},
        ]
        self.pilot.tracker.set_actions_plan(steps)
        step1_started = asyncio.Event()
        allow_step1_finish = asyncio.Event()
        ran: list[str] = []

        async def _fake_run_step(act: str, params: dict) -> str:
            ran.append(act)
            if act == "open_app":
                step1_started.set()
                await allow_step1_finish.wait()
                return "Opened Safari."
            return "unexpected"

        with (
            patch.object(self.pilot, "_run_action_step", side_effect=_fake_run_step),
            patch(
                "voxpilot.verify_action_outcome",
                new=AsyncMock(return_value=VerificationResult(verified=True, detail="ok")),
            ),
        ):
            task = asyncio.create_task(self.pilot._execute_steps(steps))
            await step1_started.wait()
            task.cancel()
            allow_step1_finish.set()
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertEqual(ran, ["open_app"])
        snap = self.pilot.tracker.snapshot()
        self.assertEqual([s["status"] for s in snap["action_steps"]], ["error", "error", "error"])

    async def test_cancellation_between_immediate_non_yielding_steps_stops_next_step(self) -> None:
        steps = [
            {"action": "open_app", "params": {"app_name": "Safari"}},
            {"action": "add_note", "params": {"title": "Never", "body": "Should not run"}},
        ]
        self.pilot.tracker.set_actions_plan(steps)
        ran: list[str] = []
        holder: dict[str, asyncio.Task] = {}

        async def _sync_step_that_cancels(act: str, params: dict) -> str:
            ran.append(act)
            # Cancel task synchronously before returning (without awaiting)
            holder["task"].cancel()
            return "Opened Safari."

        with (
            patch.object(self.pilot, "_run_action_step", side_effect=_sync_step_that_cancels),
            patch(
                "voxpilot.verify_action_outcome",
                new=AsyncMock(return_value=VerificationResult(verified=True, detail="ok")),
            ),
        ):
            task = asyncio.create_task(self.pilot._execute_steps(steps))
            holder["task"] = task
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertEqual(ran, ["open_app"])
        self.assertEqual([s["status"] for s in self.pilot.tracker.snapshot()["action_steps"]], ["error", "error"])

    async def test_cancel_active_task_aborts_process_voice_input_mid_plan(self) -> None:
        step1_entered = asyncio.Event()
        ran: list[str] = []

        async def _slow_run_step(act: str, params: dict) -> str:
            ran.append(act)
            step1_entered.set()
            await asyncio.sleep(5.0)
            return "Opened Safari."

        with (
            patch.object(self.pilot, "_run_action_step", side_effect=_slow_run_step),
            patch("voxpilot.get_active_app_context", return_value={"app": "", "window": ""}),
        ):
            cmd_task = asyncio.create_task(
                self.pilot.process_voice_input(
                    Transcription(text="open safari and set volume to 35", source="test")
                )
            )
            self.pilot._active_cmd_task = cmd_task
            await step1_entered.wait()
            await self.pilot.cancel_active_task()

        self.assertTrue(cmd_task.done())
        self.assertTrue(cmd_task.cancelled())
        self.assertEqual(ran, ["open_app"])

    async def test_snap_window_retries_once_on_transient_mismatch_never_on_permission_error(self) -> None:
        bounds = (0.0, 25.0, 1440.0, 875.0)
        steps = [{"action": "snap_window", "params": {"position": "left"}}]
        self.pilot.tracker.set_actions_plan(steps)
        with (
            patch("actions.window_tiling._get_screen_bounds", return_value=bounds),
            patch("actions.window_tiling._set_front_window_frame", return_value="Snapped Safari.") as mock_set,
            patch(
                "actions.window_tiling._get_front_window_frame",
                side_effect=[
                    ("Safari", (200.0, 200.0, 500.0, 500.0)),
                    ("Safari", (0.0, 25.0, 720.0, 875.0)),
                ],
            ),
        ):
            res, obs = await self.pilot._execute_steps(steps)

        self.assertEqual(mock_set.call_count, 2)
        self.assertEqual(res, ["Snapped Safari to left."])
        self.assertEqual(obs[0]["verified"], "true")

        # Missing Accessibility permission is permanent -> 0 retries
        self.pilot.tracker.set_actions_plan(steps)
        with (
            patch("actions.window_tiling._get_screen_bounds", return_value=bounds),
            patch(
                "actions.window_tiling._set_front_window_frame",
                return_value="Accessibility permission required for window tiling.",
            ) as mock_perm,
        ):
            p_res, p_obs = await self.pilot._execute_steps(steps)

        self.assertEqual(mock_perm.call_count, 1)
        self.assertIn("Accessibility permission required", p_res[0])
        self.assertEqual(p_obs[0]["verified"], "false")

    async def test_fast_matcher_open_app_verified_failure_reports_honestly(self) -> None:
        with (
            patch("voxpilot.get_active_app_context", return_value={"app": "", "window": ""}),
            patch("actions.mac_actions._aexec", new=AsyncMock(return_value=(0, ""))) as mock_aexec,
            patch("actions.mac_actions._get_running_app_names", return_value=set()),
        ):
            out = await self.pilot.process_voice_input(Transcription(text="open safari", source="test"))

        self.assertEqual(mock_aexec.await_count, 2)
        self.assertIn("Verification failed for open_app", out)
        self.assertFalse(self.pilot._is_trivial_ack(["open_app"], out))
        self.assertEqual(self.pilot.tracker.snapshot()["action_steps"][0]["status"], "error")


if __name__ == "__main__":
    unittest.main()
