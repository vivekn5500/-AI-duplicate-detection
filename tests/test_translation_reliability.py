"""Focused mocked unit and AppTest tests for T-12C translation reliability and privacy."""

import concurrent.futures
import importlib.metadata
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import deep_translator
import deep_translator.google as deep_translator_google
import requests
import streamlit as st
from deep_translator import GoogleTranslator
from deep_translator.exceptions import (
    LanguageNotSupportedException,
    NotValidLength,
    RequestError,
    TooManyRequests,
)
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline_utils import run_analysis_pipeline
from translation_utils import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    FAILURE_BATCH_TIMEOUT,
    FAILURE_CIRCUIT_OPEN,
    FAILURE_EMPTY_RESPONSE,
    FAILURE_LENGTH_EXCEEDED,
    FAILURE_NETWORK_ERROR,
    FAILURE_RATE_LIMITED,
    FAILURE_TIMEOUT,
    FAILURE_UNSUPPORTED_LANGUAGE,
    STATUS_FALLBACK_FAILED,
    STATUS_SKIPPED_DISABLED,
    STATUS_SKIPPED_ENGLISH,
    STATUS_SKIPPED_NON_ALPHA,
    STATUS_TRANSLATED,
    is_likely_english_for_skip,
    scoped_google_translate_timeout,
    translate_records,
)


APP_PATH = str(REPO_ROOT / "app.py")


class FakeTranslator:
    """Configurable fake translator for deterministic offline tests."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def translate(self, text):
        self.calls.append(text)
        return self.handler(text)


class TestConservativeEnglishDetection(unittest.TestCase):
    """Verify conservative English skip heuristic does not misclassify foreign text."""

    def test_clear_multi_word_english_skipped(self):
        self.assertTrue(is_likely_english_for_skip("The weather is very sunny and warm today."))
        self.assertTrue(is_likely_english_for_skip("It is extremely bright, sunny, and warm outside."))

    def test_non_english_and_accented_not_skipped(self):
        self.assertFalse(is_likely_english_for_skip("El clima está muy soleado hoy."))
        self.assertFalse(is_likely_english_for_skip("café résumé naïve"))
        self.assertFalse(is_likely_english_for_skip("आज मौसम बहुत सुहावना है"))

    def test_mixed_language_not_skipped(self):
        self.assertFalse(is_likely_english_for_skip("Order #12 está retrasado today"))
        self.assertFalse(is_likely_english_for_skip("Customer account — El clima está muy soleado"))

    def test_short_ambiguous_and_unaccented_foreign_ascii_not_skipped(self):
        self.assertFalse(is_likely_english_for_skip("OK"))
        self.assertFalse(is_likely_english_for_skip("hola amigo"))
        self.assertFalse(is_likely_english_for_skip("hola amigo como estas hoy"))
        self.assertFalse(is_likely_english_for_skip("bonjour comment allez vous"))

    def test_numeric_and_punctuation_not_classified_as_english(self):
        self.assertFalse(is_likely_english_for_skip("123456"))
        self.assertFalse(is_likely_english_for_skip("--- !!! ???"))


class TestScopedTimeoutProxy(unittest.TestCase):
    """Verify Option B scoped timeout proxy on installed deep-translator==1.11.4."""

    def test_installed_deep_translator_version(self):
        self.assertEqual(importlib.metadata.version("deep-translator"), "1.11.4")

    def test_timeout_injected_into_real_google_translator_call_and_restored(self):
        original_requests = deep_translator_google.requests
        observed = {}

        class FakeResponse:
            status_code = 200
            text = '<div class="result-container">The weather is sunny today.</div>'

            def close(self):
                observed["closed"] = True

        def fake_get(*args, **kwargs):
            observed["kwargs"] = dict(kwargs)
            return FakeResponse()

        with patch.object(requests, "get", side_effect=fake_get):
            with scoped_google_translate_timeout(timeout_seconds=10):
                self.assertIsNot(deep_translator_google.requests, original_requests)
                # Unrelated requests attributes remain intact through proxy & globally
                self.assertIs(deep_translator_google.requests.Session, requests.Session)
                self.assertIs(requests.get, requests.get)
                translated = GoogleTranslator(source="auto", target="en").translate(
                    "El clima está muy soleado hoy."
                )

        self.assertEqual(translated, "The weather is sunny today.")
        self.assertEqual(observed["kwargs"].get("timeout"), DEFAULT_REQUEST_TIMEOUT_SECONDS)
        self.assertTrue(observed.get("closed"))
        self.assertIs(deep_translator_google.requests, original_requests)

    def test_original_module_restored_after_exception(self):
        original_requests = deep_translator_google.requests
        with self.assertRaises(RuntimeError):
            with scoped_google_translate_timeout(timeout_seconds=10):
                raise RuntimeError("Boom inside scoped block")
        self.assertIs(deep_translator_google.requests, original_requests)

    def test_concurrent_sessions_isolate_timeout_and_restore_cleanly(self):
        original_requests = deep_translator_google.requests
        barrier = threading.Barrier(4)
        observed_timeouts = []
        lock = threading.Lock()

        class FakeResponse:
            status_code = 200
            text = '<div class="result-container">Hello world</div>'

            def close(self):
                pass

        def fake_get(*args, **kwargs):
            with lock:
                observed_timeouts.append(kwargs.get("timeout"))
            return FakeResponse()

        def worker(timeout_val):
            with scoped_google_translate_timeout(timeout_seconds=timeout_val):
                barrier.wait(timeout=5)
                GoogleTranslator(source="auto", target="en").translate("Hola mundo")

        with patch.object(requests, "get", side_effect=fake_get):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(worker, 10 + i) for i in range(4)]
                for fut in futures:
                    fut.result(timeout=10)

        self.assertEqual(sorted(observed_timeouts), [10, 11, 12, 13])
        self.assertIs(deep_translator_google.requests, original_requests)


class TestTranslateRecordsBehavior(unittest.TestCase):
    """Verify consent, caching, error handling, circuit breaker, and alignment."""

    def test_consent_disabled_makes_zero_external_requests(self):
        factory = Mock()
        records = [
            "El clima está muy soleado hoy.",
            "The weather is very sunny and warm today.",
        ]
        summary = translate_records(
            records,
            consent_enabled=False,
            translator_factory=factory,
        )
        factory.assert_not_called()
        self.assertEqual(summary.total, 2)
        self.assertEqual(summary.translated_count, 0)
        self.assertEqual(summary.skipped_count, 2)
        self.assertEqual(summary.fallback_count, 0)
        self.assertTrue(all(r.status == STATUS_SKIPPED_DISABLED for r in summary.results))
        self.assertEqual([r.translated_text for r in summary.results], records)

    def test_consent_enabled_translates_only_needed_and_reuses_instance_and_cache(self):
        fake = FakeTranslator(lambda t: f"[EN] {t}")
        factory = Mock(return_value=fake)
        records = [
            "The weather is very sunny and warm today.",  # skipped English
            "12345 !!!",  # skipped non-alpha
            "El clima está muy soleado hoy.",  # translated
            "Order #12 está retrasado",  # mixed -> translated
            "El clima está muy soleado hoy.",  # repeated -> cached
            "hola amigo",  # short ambiguous -> translated
            "café résumé",  # accented Latin -> translated
        ]

        summary = translate_records(
            records,
            consent_enabled=True,
            translator_factory=factory,
        )

        # Single translator instance reused for the entire run
        factory.assert_called_once()
        # Repeated record was NOT sent twice
        self.assertEqual(
            fake.calls,
            [
                "El clima está muy soleado hoy.",
                "Order #12 está retrasado",
                "hola amigo",
                "café résumé",
            ],
        )
        self.assertEqual(summary.total, 7)
        self.assertEqual(summary.skipped_count, 2)
        self.assertEqual(summary.translated_count, 5)
        self.assertEqual(summary.fallback_count, 0)
        self.assertEqual(summary.results[0].status, STATUS_SKIPPED_ENGLISH)
        self.assertEqual(summary.results[1].status, STATUS_SKIPPED_NON_ALPHA)
        self.assertEqual(summary.results[4].index, 4)
        self.assertEqual(
            summary.results[4].translated_text,
            "[EN] El clima está muy soleado hoy.",
        )

    def test_empty_response_falls_back_and_records_failure(self):
        fake = FakeTranslator(lambda t: "   ")
        summary = translate_records(
            ["El clima está muy soleado hoy."],
            consent_enabled=True,
            translator_factory=lambda: fake,
        )
        self.assertEqual(summary.fallback_count, 1)
        self.assertEqual(summary.failure_reasons, {FAILURE_EMPTY_RESPONSE: 1})
        res = summary.results[0]
        self.assertEqual(res.status, STATUS_FALLBACK_FAILED)
        self.assertTrue(res.used_fallback)
        self.assertEqual(res.translated_text, "El clima está muy soleado hoy.")

    def test_timeout_unsupported_language_and_over_5000_chars(self):
        def handler(text):
            if "timeout" in text:
                raise requests.exceptions.Timeout("Timed out")
            if "unsupported" in text:
                raise LanguageNotSupportedException("xx")
            if "notvalidlen" in text:
                raise NotValidLength(text, 1, 5000)
            return "Translated OK"

        fake = FakeTranslator(handler)
        over_5000 = "palabra " * 700  # > 5000 chars, non-English marker
        records = [
            "timeout palabra uno",
            "unsupported palabra dos",
            over_5000,
            "notvalidlen palabra tres",
            "hola mundo",
        ]
        summary = translate_records(
            records,
            consent_enabled=True,
            translator_factory=lambda: fake,
        )
        self.assertEqual(summary.total, 5)
        self.assertEqual(summary.translated_count, 1)
        self.assertEqual(summary.fallback_count, 4)
        self.assertEqual(summary.results[0].failure_reason, FAILURE_TIMEOUT)
        self.assertEqual(summary.results[1].failure_reason, FAILURE_UNSUPPORTED_LANGUAGE)
        self.assertEqual(summary.results[2].failure_reason, FAILURE_LENGTH_EXCEEDED)
        self.assertEqual(summary.results[3].failure_reason, FAILURE_LENGTH_EXCEEDED)
        self.assertEqual(summary.results[4].translated_text, "Translated OK")
        # Over-5000 record rejected before calling translator.translate()
        self.assertNotIn(over_5000, fake.calls)
        self.assertEqual([r.index for r in summary.results], [0, 1, 2, 3, 4])

    def test_http_429_stops_additional_provider_calls(self):
        def handler(text):
            raise TooManyRequests()

        fake = FakeTranslator(handler)
        records = ["hola uno", "hola dos", "hola tres"]
        summary = translate_records(
            records,
            consent_enabled=True,
            translator_factory=lambda: fake,
        )
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(summary.fallback_count, 3)
        self.assertEqual(summary.failure_reasons, {FAILURE_RATE_LIMITED: 3})

    def test_circuit_breaker_opens_after_three_consecutive_network_failures(self):
        def handler(text):
            raise RequestError("Network outage")

        fake = FakeTranslator(handler)
        records = ["uno", "dos", "tres", "cuatro", "cinco"]
        summary = translate_records(
            records,
            consent_enabled=True,
            translator_factory=lambda: fake,
            consecutive_failure_limit=3,
        )
        self.assertEqual(len(fake.calls), 3)
        self.assertEqual(summary.fallback_count, 5)
        self.assertEqual(
            summary.failure_reasons,
            {FAILURE_NETWORK_ERROR: 3, FAILURE_CIRCUIT_OPEN: 2},
        )

    def test_batch_budget_exceeded_stops_remaining_calls(self):
        fake = FakeTranslator(lambda t: "ok")
        summary = translate_records(
            ["uno", "dos"],
            consent_enabled=True,
            translator_factory=lambda: fake,
            batch_budget_seconds=0.0,
        )
        self.assertEqual(len(fake.calls), 0)
        self.assertEqual(summary.failure_reasons, {FAILURE_BATCH_TIMEOUT: 2})

    def test_partial_batch_failure_preserves_order_and_pipeline_compatibility(self):
        fake = FakeTranslator(
            lambda t: (_ for _ in ()).throw(requests.exceptions.ConnectionError("down"))
            if "fail" in t
            else "The weather is sunny today"
        )
        records = [
            "The weather is very sunny and warm today.",
            "fail palabra uno",
            "El clima está muy soleado hoy.",
        ]

        result = run_analysis_pipeline(
            records=records,
            translate_fn=None,
            clean_fn=lambda t: t.lower(),
            encode_fn=lambda texts: [[1.0, 0.0]] * len(texts),
            similarity_fn=lambda embs: [[1.0] * len(embs)] * len(embs),
            keyword_fn=lambda t: [t.split()[0]],
            batch_translate_fn=lambda recs: translate_records(
                recs, consent_enabled=True, translator_factory=lambda: fake
            ),
        )

        self.assertEqual(result["original_data"], records)
        self.assertEqual(
            result["cleaned_data"],
            [
                "the weather is very sunny and warm today.",
                "fail palabra uno",
                "the weather is sunny today",
            ],
        )
        summary = result["translation_summary"]
        self.assertEqual(summary.skipped_count, 1)
        self.assertEqual(summary.translated_count, 1)
        self.assertEqual(summary.fallback_count, 1)


class TestStreamlitConsentAndFailureReporting(unittest.TestCase):
    """AppTest checks for default-off consent, privacy disclosure, and warning UI."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_consent_defaults_unchecked_and_disclosed_with_zero_external_calls(self):
        fake_model = Mock()
        fake_model.encode.return_value = [
            [1.0, 0.0],
            [0.95, 0.05],
        ]

        with patch("model_utils.SentenceTransformer", return_value=fake_model), patch(
            "deep_translator.GoogleTranslator.translate",
            side_effect=AssertionError("GoogleTranslator must not be called when consent is False"),
        ) as mocked_translate:
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()

            next(b for b in at.sidebar.button if b.label == "Advanced Settings").click()
            at.run()
            checkboxes = at.get("checkbox")
            self.assertEqual(len(checkboxes), 1)
            self.assertEqual(
                checkboxes[0].label,
                "Allow sending records that require translation to Google Translate",
            )
            self.assertFalse(checkboxes[0].value)

            settings_captions = "\n".join(c.value for c in at.get("caption"))
            self.assertIn("Google Translate", settings_captions)
            self.assertIn("confidential", settings_captions.lower())

            next(b for b in at.sidebar.button if b.label == "Find Duplicates").click()
            at.run()
            at.text_area[0].set_value(
                "The weather is sunny today.\nEl clima está muy soleado hoy."
            )
            at.button[0].click()
            at.run()

            mocked_translate.assert_not_called()
            self.assertEqual(list(at.exception), [])
            self.assertEqual(at.session_state["translation_summary"].skipped_count, 2)
            self.assertEqual(at.session_state["translation_summary"].translated_count, 0)

    def test_partial_translation_failure_visibly_warned_when_consent_enabled(self):
        fake_model = Mock()
        fake_model.encode.return_value = [
            [1.0, 0.0],
            [0.2, 0.8],
        ]

        with patch("model_utils.SentenceTransformer", return_value=fake_model), patch(
            "deep_translator.GoogleTranslator.translate",
            side_effect=requests.exceptions.Timeout("Network timeout"),
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            next(b for b in at.sidebar.button if b.label == "Advanced Settings").click()
            at.run()
            at.checkbox[0].set_value(True)
            at.run()
            next(b for b in at.sidebar.button if b.label == "Find Duplicates").click()
            at.run()
            at.text_area[0].set_value(
                "The weather is very sunny and warm today.\nEl clima está muy soleado hoy."
            )
            at.button[0].click()
            at.run()

            self.assertEqual(list(at.exception), [])
            warnings = [w.value for w in at.warning]
            self.assertTrue(
                any("Translation fell back to original text" in w for w in warnings),
                f"Expected fallback warning in {warnings}",
            )
            self.assertTrue(
                any("Multilingual matching accuracy may be reduced" in w for w in warnings)
            )


if __name__ == "__main__":
    unittest.main()
