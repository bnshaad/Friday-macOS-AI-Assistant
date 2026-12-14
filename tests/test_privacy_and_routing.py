"""Automated tests for centralized privacy enforcement, AI routing, and provider tracking."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard import PipelineTracker
from engines.base import AIResponse, ToolCall
from engines.fast_matcher import match_compound
from engines.gemini_engine import GeminiEngine
from engines.ollama_engine import OllamaEngine
from engines.privacy import (
    CloudConsentRequired,
    PrivacyPolicy,
    is_sensitive_text,
    strip_sensitive_context_for_cloud,
)
from engines.router import IntentRouter


def _make_config(local_only: bool = False) -> tuple[dict, dict]:
    ai_cfg = {
        "default_engine": "qwen_local",
        "router_engine": "qwen_local",
        "engines": {
            "qwen_local": {
                "type": "ollama",
                "model": "qwen3.5:4b",
                "base_url": "http://localhost:11434",
                "use_for": [
                    "quick_answer",
                    "complex_reasoning",
                    "code_generation",
                    "creative_writing",
                    "email_calendar",
                ],
            },
            "gemini": {
                "type": "gemini",
                "model": "gemini-3.8-flash",
                "api_key": "fake-test-key",
                "use_for": ["web_search", "research"],
            },
        },
    }
    privacy_cfg = {"local_only": local_only, "require_cloud_consent": True}
    return ai_cfg, privacy_cfg


class TestFastMatcherAndClassification(unittest.TestCase):
    def test_deterministic_and_compound_routing(self) -> None:
        steps = match_compound("open safari and set volume to 35", active_app="")
        self.assertIsNotNone(steps)
        assert steps is not None
        self.assertEqual([s.action for s in steps], ["open_app", "set_volume"])
        self.assertEqual(steps[1].params["level"], 35)

    def test_browser_shortcuts_do_not_emit_run_shell(self) -> None:
        for phrase, expected_cmd in (
            ("new tab", "new_tab"),
            ("refresh page", "reload"),
            ("save file", "save_document"),
        ):
            steps = match_compound(phrase, active_app="Safari")
            self.assertIsNotNone(steps)
            assert steps is not None
            self.assertEqual(steps[0].action, "window_control")
            self.assertEqual(steps[0].params["command"], expected_cmd)

    def test_sensitive_text_detection_and_memory_stripping(self) -> None:
        self.assertEqual(is_sensitive_text("what is in my email inbox"), "email_calendar")
        self.assertEqual(is_sensitive_text("read my clipboard"), "clipboard")
        self.assertEqual(is_sensitive_text("what is on my screen"), "screenshot")
        raw = "Search flights to Tokyo\n[Active app: Safari — Google]\nUser memory/preferences:\n- email: secret@example.com"
        cleaned = strip_sensitive_context_for_cloud(raw)
        self.assertEqual(cleaned, "Search flights to Tokyo")


class TestLocalOnlyAndPrivacyEnforcement(unittest.IsolatedAsyncioTestCase):
    async def test_gemini_engine_blocks_direct_calls_in_local_only_mode(self) -> None:
        policy = PrivacyPolicy(local_only=True, require_cloud_consent=True)
        eng = GeminiEngine({"api_key": "fake-key"}, privacy=policy)
        # Ensure network session is never created/used
        eng._get_session = MagicMock(side_effect=AssertionError("Network must not be called in Local-Only Mode"))

        resp = await eng.generate("hello world")
        self.assertEqual(resp.model, "gemini-blocked-error")
        self.assertIn("Local-Only Mode", resp.text)

        with self.assertRaises(RuntimeError):
            async for _ in eng.generate_stream("hello world"):
                pass

        self.assertFalse(await eng.health_check())

    async def test_router_enforces_local_only_and_strips_memory(self) -> None:
        ai_cfg, p_cfg = _make_config(local_only=True)
        router = IntentRouter(ai_cfg, privacy_config=p_cfg)
        qwen = router.engines["qwen_local"]
        gemini = router.engines["gemini"]

        qwen.generate = AsyncMock(
            return_value=AIResponse(text="42", engine_name="qwen_local", model="qwen3.5:4b")
        )
        gemini.generate = AsyncMock(side_effect=AssertionError("Gemini must never be called when local_only=True"))

        # General reasoning uses local Qwen
        intent, resp = await router.route("compare quicksort and mergesort")
        self.assertEqual(resp.engine_name, "qwen_local")
        self.assertEqual(router.last_provider, "local")

        # Live web search in Local-Only Mode refuses rather than pretending live lookup
        intent2, resp2 = await router.route("search Google for cheapest flight to Tokyo")
        self.assertEqual(intent2, "web_search")
        self.assertEqual(resp2.engine_name, "blocked")
        self.assertEqual(router.last_provider, "blocked")
        await router.close()

    async def test_memory_never_uploaded_to_cloud_even_when_cloud_allowed(self) -> None:
        ai_cfg, p_cfg = _make_config(local_only=False)
        router = IntentRouter(ai_cfg, privacy_config=p_cfg)

        seen_prompts: list[str] = []

        async def _fake_gen(prompt: str, conversation=None, **_kwargs):
            seen_prompts.append(prompt)
            return AIResponse(text="Summary ready.", engine_name="gemini", model="gemini-3.8-flash")

        router.engines["gemini"].generate = AsyncMock(side_effect=_fake_gen)
        # Route a web_search query that carries injected memory suffix
        prompt_with_mem = "search Google for latest fusion breakthroughs\nUser memory/preferences:\n- password hint: alpha"
        _, resp = await router.route(prompt_with_mem, raw_text="search Google for latest fusion breakthroughs")
        self.assertEqual(resp.engine_name, "gemini")
        self.assertEqual(router.last_provider, "cloud")
        self.assertTrue(all("User memory/preferences" not in p for p in seen_prompts))
        self.assertTrue(all("alpha" not in p for p in seen_prompts))

        # Also test GeminiEngine's own built-in stripping directly
        stripped = strip_sensitive_context_for_cloud(prompt_with_mem)
        self.assertNotIn("alpha", stripped)
        self.assertNotIn("User memory", stripped)
        await router.close()

    async def test_sensitive_tasks_prefer_local_and_require_consent_before_cloud(self) -> None:
        ai_cfg, p_cfg = _make_config(local_only=False)
        router = IntentRouter(ai_cfg, privacy_config=p_cfg)
        qwen = router.engines["qwen_local"]
        gemini = router.engines["gemini"]

        # 1. Local Qwen succeeds on study_file -> never contacts Gemini
        with tempfile.NamedTemporaryFile(suffix=".txt", mode="w", delete=False) as tmp:
            tmp.write("Quarterly budget notes: save 20 percent.")
            txt_path = Path(tmp.name)
        try:
            qwen.generate = AsyncMock(
                return_value=AIResponse(text="Save 20 percent.", engine_name="qwen_local", model="qwen3.5:4b")
            )
            gemini.generate = AsyncMock(side_effect=AssertionError("Gemini should not run when local succeeds"))
            out = await router.study_file(file_query=str(txt_path), prompt="summarize")
            self.assertIn("Save 20 percent", out)
            self.assertEqual(router.last_provider, "local")

            # 2. Local Qwen fails -> asks permission BEFORE calling Gemini
            qwen.generate = AsyncMock(
                return_value=AIResponse(text="Ollama error: down", engine_name="qwen_local", model="qwen3.5:4b-error")
            )
            gemini.generate = AsyncMock(
                return_value=AIResponse(text="Cloud summary.", engine_name="gemini", model="gemini-3.8-flash")
            )
            with self.assertRaises(CloudConsentRequired):
                await router.study_file(file_query=str(txt_path), prompt="summarize", cloud_approved=False)
            gemini.generate.assert_not_called()

            # 3. With explicit cloud_approved=True, Gemini is permitted and provider reports 'cloud'
            out_cloud = await router.study_file(file_query=str(txt_path), prompt="summarize", cloud_approved=True)
            self.assertIn("Cloud summary", out_cloud)
            self.assertEqual(router.last_provider, "cloud")
            gemini.generate.assert_called_once()
        finally:
            txt_path.unlink(missing_ok=True)

    async def test_morning_briefing_never_sends_email_or_calendar_to_cloud(self) -> None:
        ai_cfg, p_cfg = _make_config(local_only=False)
        router = IntentRouter(ai_cfg, privacy_config=p_cfg)
        router.engines["qwen_local"].generate = AsyncMock(
            return_value=AIResponse(text="Ollama error", engine_name="qwen_local", model="qwen3.5:4b-error")
        )
        router.engines["gemini"].generate = AsyncMock(
            side_effect=AssertionError("Email/Calendar briefing must NEVER go to Gemini")
        )

        with (
            patch("engines.router.system_info", new=AsyncMock(return_value="8:00 AM")),
            patch("engines.router.get_calendar", new=AsyncMock(return_value="Standup at 10 AM")),
            patch("engines.router.read_mail", new=AsyncMock(return_value="Boss: Secret salary review")),
        ):
            out = await router.morning_briefing()
        self.assertIn("Standup at 10 AM", out)
        self.assertNotIn("Secret salary review", out)
        self.assertEqual(router.last_provider, "local")

    async def test_provider_indicator_in_tracker(self) -> None:
        tracker = PipelineTracker(stt_mode="direct_mic", model_name="qwen3.5:4b")
        tracker.set_controls(local_only=False)
        tracker.set_routing("AI Router", "web_search", "gemini")
        snap = tracker.snapshot()
        self.assertEqual(snap["provider_mode"], "cloud")
        self.assertFalse(snap["local_only"])

        tracker.set_controls(local_only=True)
        tracker.set_provider("blocked", "blocked")
        snap2 = tracker.snapshot()
        self.assertTrue(snap2["local_only"])
        self.assertEqual(snap2["provider_mode"], "blocked")

    async def test_voxpilot_sensitive_cloud_consent_yes_and_no_flow(self) -> None:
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

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cfg = tdir / "settings.yaml"
            cfg.write_text(
                """
privacy:
  local_only: false
  require_cloud_consent: true
safety:
  allow_shell: false
ai:
  default_engine: qwen_local
  engines:
    qwen_local:
      type: ollama
      model: qwen3.5:4b
    gemini:
      type: gemini
      model: gemini-3.8-flash
      api_key: fake-key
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
            sample = tdir / "note.txt"
            sample.write_text("Private exam sheet.")
            orig_data = sys.modules["voxpilot"].DATA_DIR
            sys.modules["voxpilot"].DATA_DIR = tdir
            try:
                pilot = Friday(config_path=str(cfg), manage_hush=False)
                pilot.stt = _DummySTT()
                pilot.tts = _DummyTTS()
                pilot.memory.remember("secret_pin", "9999")

                # Local AI unavailable on study_file -> must ask cloud consent first
                pilot.router.engines["qwen_local"].generate = AsyncMock(
                    return_value=AIResponse(text="Ollama error", engine_name="qwen_local", model="qwen3.5:4b-error")
                )
                gemini_calls: list[str] = []

                async def _gem_ok(prompt: str, **_kw):
                    gemini_calls.append(prompt)
                    return AIResponse(text="Cloud analysis done.", engine_name="gemini", model="gemini-3.8-flash")

                pilot.router.engines["gemini"].generate = AsyncMock(side_effect=_gem_ok)
                with patch.object(pilot.router, "_resolve_student_file", return_value=sample):
                    out_ask = await pilot.process_voice_input(
                        Transcription(text="analyze my document", source="test")
                    )
                    self.assertIn("Say yes or no", out_ask)
                    self.assertEqual(len(gemini_calls), 0)
                    self.assertEqual(pilot.tracker.snapshot()["pending_confirmation"]["type"], "cloud_consent")

                    # Say "no" -> never contacts Gemini
                    out_no = await pilot.process_voice_input(Transcription(text="no", source="test"))
                    self.assertIn("Keeping everything local", out_no)
                    self.assertEqual(len(gemini_calls), 0)

                    # Trigger again then say "yes" -> runs on Gemini without leaking stored memory
                    await pilot.process_voice_input(Transcription(text="analyze my document", source="test"))
                    out_yes = await pilot.process_voice_input(Transcription(text="yes", source="test"))
                    self.assertIn("Cloud analysis done", out_yes)
                    self.assertEqual(len(gemini_calls), 1)
                    self.assertNotIn("9999", gemini_calls[0])
                    self.assertEqual(pilot.tracker.snapshot()["provider_mode"], "cloud")
            finally:
                sys.modules["voxpilot"].DATA_DIR = orig_data


if __name__ == "__main__":
    unittest.main()
