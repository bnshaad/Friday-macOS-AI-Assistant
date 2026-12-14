"""Automated tests for long-PDF retrieval, offline search honesty, and error/streaming reliability."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engines.base import AIResponse
from engines.privacy import CloudConsentRequired
from engines.router import IntentRouter


def _cfg(local_only: bool = False, api_key: str = "fake-key") -> tuple[dict, dict]:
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
                "api_key": api_key,
                "use_for": ["web_search", "research"],
            },
        },
    }
    return ai, {"local_only": local_only, "require_cloud_consent": True}


class TestPDFTargetedRetrieval(unittest.TestCase):
    def test_selects_later_relevant_pages_beyond_12000_char_limit(self) -> None:
        # Build a 60-page simulated PDF (>24,000 chars before page 42)
        pages = [(i, ("Introductory background filler words. " * 22).strip()) for i in range(1, 61)]
        pages[41] = (
            42,
            "Chapter 5 covers scaled dot-product attention, multi-head self-attention, and positional encodings.",
        )

        selected, primary_idx = IntentRouter._select_relevant_pdf_text(
            pages, page_count=60, prompt="What does chapter 5 say about multi-head attention?", max_chars=4000
        )
        self.assertIn("[Page 42]", selected)
        self.assertIn("scaled dot-product attention", selected)
        self.assertLessEqual(len(selected), 4000)
        self.assertEqual(primary_idx, 41)

    def test_broad_summary_samples_across_start_middle_and_end(self) -> None:
        pages = [(i, f"Section {i} discusses unique topic number {i} in detail.") for i in range(1, 31)]
        selected, _ = IntentRouter._select_relevant_pdf_text(
            pages, page_count=30, prompt="Summarize the key points", max_chars=4000
        )
        self.assertIn("[Page 1]", selected)
        self.assertIn("[Page 30]", selected)


class TestOfflineSearchAndReliability(unittest.IsolatedAsyncioTestCase):
    async def test_offline_search_does_not_hallucinate_with_local_model(self) -> None:
        ai, priv = _cfg(local_only=True)
        router = IntentRouter(ai, privacy_config=priv)
        router.engines["qwen_local"].generate = AsyncMock(
            side_effect=AssertionError("Local Qwen must NOT be called to guess live flight prices offline")
        )
        router.engines["gemini"].generate = AsyncMock(
            side_effect=AssertionError("Gemini must NOT be called in Local-Only Mode")
        )

        with patch("engines.router.web_search", new=AsyncMock(return_value="Searching google for cheapest flight to Tokyo.")):
            out = await router.smart_search("cheapest flight to Tokyo")
        self.assertIn("Unable to verify live online information", out)
        self.assertEqual(router.last_provider, "blocked")

    async def test_gemini_unavailable_search_reports_unable_to_verify(self) -> None:
        ai, priv = _cfg(local_only=False, api_key="fake-key")
        router = IntentRouter(ai, privacy_config=priv)
        router.engines["gemini"].generate = AsyncMock(
            return_value=AIResponse(text="Gemini timed out after 8s.", engine_name="gemini", model="gemini-error")
        )
        router.engines["qwen_local"].generate = AsyncMock(
            side_effect=AssertionError("Local Qwen must NOT invent live facts when Gemini fails")
        )

        with patch("engines.router.web_search", new=AsyncMock(return_value="Searching google for Tokyo weather.")):
            out = await router.smart_search("Tokyo weather today")
        self.assertIn("Unable to verify live online information", out)
        self.assertIn("Searching google", out)

    async def test_cloud_search_labels_retrieved_web_information(self) -> None:
        ai, priv = _cfg(local_only=False, api_key="fake-key")
        router = IntentRouter(ai, privacy_config=priv)
        router.engines["gemini"].generate = AsyncMock(
            return_value=AIResponse(text="Round-trip fares start around 850 USD.", engine_name="gemini", model="gemini-3.8-flash")
        )
        with patch("engines.router.web_search", new=AsyncMock(return_value="Searching google for Tokyo flights.")):
            out = await router.smart_search("Tokyo flights price")
        self.assertIn("Information retrieved from the web (Cloud AI)", out)
        self.assertIn("850 USD", out)
        self.assertEqual(router.last_provider, "cloud")

    async def test_local_model_unavailable_fails_honestly_without_silent_cloud_upload(self) -> None:
        ai, priv = _cfg(local_only=False, api_key="fake-key")
        router = IntentRouter(ai, privacy_config=priv)
        router.engines["qwen_local"].generate = AsyncMock(
            return_value=AIResponse(text="Ollama error: connection refused", engine_name="qwen_local", model="qwen3.5:4b-error")
        )
        router.engines["gemini"].generate = AsyncMock(
            side_effect=AssertionError("Must never silently escalate failed local Qwen call to Gemini")
        )
        _, resp = await router.route("explain recursion briefly")
        self.assertEqual(resp.engine_name, "blocked")
        self.assertIn("Local AI could not complete", resp.text)

    async def test_empty_and_malformed_ai_responses_handled_gracefully(self) -> None:
        ai, priv = _cfg(local_only=True)
        router = IntentRouter(ai, privacy_config=priv)
        router.engines["qwen_local"].generate = AsyncMock(
            return_value=AIResponse(text="", engine_name="qwen_local", model="qwen3.5:4b")
        )
        _, resp = await router.route("why is the sky blue")
        self.assertEqual(resp.engine_name, "blocked")
        self.assertTrue(len(resp.text) > 0)

    async def test_streaming_fallback_from_gemini_failure_to_local_qwen(self) -> None:
        ai, priv = _cfg(local_only=False, api_key="fake-key")
        ai["engines"]["gemini"]["use_for"] = ["complex_reasoning", "web_search"]
        ai["engines"]["qwen_local"]["use_for"] = ["quick_answer"]
        router = IntentRouter(ai, privacy_config=priv)

        async def _broken_gemini_stream(*_a, **_kw):
            if False:
                yield ""
            raise RuntimeError("Gemini SSE HTTP 503")

        async def _local_stream(*_a, **_kw):
            yield "Fallback local "
            yield "answer works."

        router.engines["gemini"].generate_stream = _broken_gemini_stream
        router.engines["qwen_local"].generate_stream = _local_stream

        intent, eng_name, it = await router.route_stream(
            "compare quicksort and mergesort", "compare quicksort and mergesort"
        )
        chunks = [c async for c in it]
        self.assertEqual(intent, "complex_reasoning")
        self.assertEqual(eng_name, "gemini")
        self.assertEqual("".join(chunks), "Fallback local answer works.")
        self.assertEqual(router.last_provider, "local")
        await router.close()


if __name__ == "__main__":
    unittest.main()
