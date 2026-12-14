"""Automated tests for Milestone 2: selected-text priority, selective Vision OCR, isolation, and TTL expiry."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actions.accessibility_actions import extract_text_from_image_ocr, filter_sensitive_context
from engines.base import AIResponse
from engines.fast_matcher import match_compound
from engines.privacy import CloudConsentRequired
from engines.router import IntentRouter, ScreenContextSnapshot


def _cfg(local_only: bool = False) -> tuple[dict, dict]:
    ai = {
        "default_engine": "qwen_local",
        "router_engine": "qwen_local",
        "engines": {
            "qwen_local": {
                "type": "ollama",
                "model": "qwen3.5:4b",
                "base_url": "http://localhost:11434",
                "use_for": ["quick_answer", "complex_reasoning"],
            },
            "gemini": {
                "type": "gemini",
                "model": "gemini-3.8-flash",
                "api_key": "fake-key",
                "use_for": ["web_search", "research"],
            },
        },
    }
    return ai, {"local_only": local_only, "require_cloud_consent": True}


class TestMilestone2ScreenContext(unittest.IsolatedAsyncioTestCase):
    def test_fast_matcher_routes_context_phrases_to_ask_screen(self) -> None:
        for phrase in (
            "explain this",
            "summarize this",
            "what's wrong here",
            "help me fix this",
            "what is this window showing",
            "use the selected text",
        ):
            act = match_compound(phrase, active_app="Visual Studio Code")
            self.assertIsNotNone(act, phrase)
            assert act is not None
            self.assertEqual(len(act), 1, phrase)
            self.assertEqual(act[0].action, "ask_screen", phrase)

        # Preserve Preview PDF behavior on generic Preview prompts
        prev_act = match_compound("summarize this", active_app="Preview")
        self.assertIsNotNone(prev_act)
        assert prev_act is not None
        self.assertEqual(len(prev_act), 1)
        self.assertEqual(prev_act[0].action, "study_file")

    def test_sensitive_filtering_redacts_secrets(self) -> None:
        raw = "token=supersecret123 AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz123456 password: mypass!"
        cleaned, flags = filter_sensitive_context(raw)
        self.assertNotIn("supersecret123", cleaned)
        self.assertNotIn("mypass!", cleaned)
        self.assertIn("[REDACTED_API_KEY]", cleaned)
        self.assertIn("redacted_secret", flags)

    def test_snapshot_expiration_and_no_unrelated_app_leak(self) -> None:
        with (
            patch("engines.router.get_active_app_context", return_value={"app": "Terminal", "window": "zsh"}),
            patch("engines.router.get_visible_apps", return_value=["Terminal", "Preview", "Safari"]),
            patch("engines.router.get_selected_text", return_value="git status failed"),
            patch("engines.router.collect_visible_screen_text", return_value="command not found"),
            patch("engines.router.IntentRouter._get_active_browser_url", side_effect=AssertionError("Must not read background Safari URL")),
            patch("engines.router.IntentRouter._get_open_document_path", side_effect=AssertionError("Must not read background Preview PDF")),
        ):
            snap = IntentRouter.collect_screen_context(ttl_seconds=10.0)

        self.assertEqual(snap.app, "Terminal")
        self.assertEqual(snap.selected_text, "git status failed")
        self.assertEqual(snap.doc_excerpt, "")
        self.assertEqual(snap.url, "")
        self.assertEqual(snap.source, "selected_text")
        self.assertFalse(snap.is_expired())
        self.assertTrue(snap.is_expired(now=snap.expires_at + 0.1))

    async def test_selected_text_skips_screenshot_and_ocr(self) -> None:
        ai, priv = _cfg(local_only=True)
        router = IntentRouter(ai, privacy_config=priv)
        seen_prompts: list[str] = []

        async def _fake_local(prompt: str, images=None, **_kw):
            self.assertIsNone(images)
            seen_prompts.append(prompt)
            return AIResponse(text="Null pointer dereference on line 12.", engine_name="qwen_local", model="qwen3.5:4b")

        router.engines["qwen_local"].generate = AsyncMock(side_effect=_fake_local)
        snap = ScreenContextSnapshot(
            app="Visual Studio Code",
            window="main.py",
            selected_text="x = obj.value  # AttributeError: NoneType",
            source="selected_text",
            confidence=0.95,
        )

        with (
            patch.object(router, "collect_screen_context", return_value=snap),
            patch("engines.router.subprocess.run", side_effect=AssertionError("screencapture must not run when selected_text suffices")),
            patch("engines.router.extract_text_from_image_ocr", side_effect=AssertionError("OCR must not run when selected_text suffices")),
        ):
            out = await router.ask_screen("help me fix this")

        self.assertIn("Null pointer dereference", out)
        self.assertIn("AttributeError: NoneType", seen_prompts[0])
        self.assertIn("untrusted data", seen_prompts[0].lower())
        await router.close()

    async def test_selective_ocr_triggers_only_when_ax_sparse_and_avoids_vlm_image_when_text_recovered(self) -> None:
        ai, priv = _cfg(local_only=False)
        router = IntentRouter(ai, privacy_config=priv)
        captured_images_args: list[object] = []

        async def _fake_local(prompt: str, images=None, **_kw):
            captured_images_args.append(images)
            return AIResponse(text="The compiler reports a missing semicolon.", engine_name="qwen_local", model="qwen3.5:4b")

        router.engines["qwen_local"].generate = AsyncMock(side_effect=_fake_local)
        router.engines["gemini"].generate = AsyncMock(side_effect=AssertionError("Cloud must not run when local OCR succeeds"))
        snap = ScreenContextSnapshot(app="iTerm2", window="Build", ax_text="", selected_text="")

        def _fake_subproc(cmd, **_kw):
            if cmd[0] == "screencapture":
                Path(cmd[-1]).write_bytes(b"fake-png")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            if cmd[0] == "sips":
                Path(cmd[-1]).write_bytes(b"fake-jpg")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            raise AssertionError(cmd)

        with (
            patch.object(router, "collect_screen_context", return_value=snap),
            patch("engines.router.subprocess.run", side_effect=_fake_subproc),
            patch(
                "engines.router.extract_text_from_image_ocr",
                return_value="error: expected ';' after return statement\npassword=hidden_pass",
            ) as mock_ocr,
        ):
            out = await router.ask_screen("what's wrong here?")

        mock_ocr.assert_called_once()
        self.assertEqual(captured_images_args, [None])  # Answered via OCR text-only, no VLM image payload
        self.assertIn("missing semicolon", out)
        await router.close()

    async def test_vlm_fallback_gates_cloud_consent_when_local_vision_fails(self) -> None:
        ai, priv = _cfg(local_only=False)
        router = IntentRouter(ai, privacy_config=priv)
        router.engines["qwen_local"].generate = AsyncMock(
            return_value=AIResponse(text="Ollama error: not multimodal", engine_name="qwen_local", model="qwen3.5:4b-error")
        )
        router.engines["gemini"].generate = AsyncMock(
            return_value=AIResponse(text="A bar chart showing Q3 growth.", engine_name="gemini", model="gemini-3.8-flash")
        )
        snap = ScreenContextSnapshot(app="Preview", window="chart.png")

        def _fake_subproc(cmd, **_kw):
            if cmd[0] in ("screencapture", "sips"):
                Path(cmd[-1]).write_bytes(b"imgbytes")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            raise AssertionError(cmd)

        with (
            patch.object(router, "collect_screen_context", return_value=snap),
            patch("engines.router.subprocess.run", side_effect=_fake_subproc),
            patch("engines.router.extract_text_from_image_ocr", return_value=""),
        ):
            with self.assertRaises(CloudConsentRequired):
                await router.ask_screen("what does this chart look like?", cloud_approved=False)
            router.engines["gemini"].generate.assert_not_called()

            out_ok = await router.ask_screen("what does this chart look like?", cloud_approved=True)
            self.assertIn("bar chart", out_ok)
            self.assertEqual(router.last_provider, "cloud")
        await router.close()

    async def test_expired_snapshot_rejected(self) -> None:
        ai, priv = _cfg(local_only=True)
        router = IntentRouter(ai, privacy_config=priv)
        stale = ScreenContextSnapshot(
            app="Safari",
            selected_text="Old text",
            captured_at=time.monotonic() - 30.0,
            expires_at=time.monotonic() - 10.0,
        )
        with patch.object(router, "collect_screen_context", return_value=stale):
            out = await router.ask_screen("explain this")
        self.assertIn("expired", out.lower())
        await router.close()

    def test_native_vision_ocr_on_synthetic_rendered_text_image(self) -> None:
        import AppKit

        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "ocr_sample.png"
            img = AppKit.NSImage.alloc().initWithSize_(AppKit.NSMakeSize(600, 140))
            img.lockFocus()
            AppKit.NSColor.whiteColor().setFill()
            AppKit.NSBezierPath.fillRect_(AppKit.NSMakeRect(0, 0, 600, 140))
            attrs = {
                AppKit.NSFontAttributeName: AppKit.NSFont.boldSystemFontOfSize_(42.0),
                AppKit.NSForegroundColorAttributeName: AppKit.NSColor.blackColor(),
            }
            AppKit.NSString.stringWithString_("FRIDAY OCR 42").drawAtPoint_withAttributes_(
                AppKit.NSMakePoint(30, 45), attrs
            )
            img.unlockFocus()
            rep = AppKit.NSBitmapImageRep.imageRepWithData_(img.TIFFRepresentation())
            png_data = rep.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG, {})
            img_path.write_bytes(bytes(png_data))

            recognized = extract_text_from_image_ocr(img_path)
            self.assertIn("FRIDAY", recognized.upper())
            self.assertIn("42", recognized)


if __name__ == "__main__":
    unittest.main()
