"""Focused unit and AppTest tests for T-12B safe lazy model loading."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_utils import (
    DEFAULT_MODEL_NAME,
    ModelLoadError,
    load_sentence_transformer,
)


APP_PATH = str(REPO_ROOT / "app.py")


class TestModelLoaderUnit(unittest.TestCase):
    """Unit tests for load_sentence_transformer() online, offline-cache, and error paths."""

    def test_successful_online_model_loading(self):
        fake_model = Mock()

        def fake_cls(model_name, local_files_only=False):
            return fake_model

        loaded = load_sentence_transformer(DEFAULT_MODEL_NAME, model_cls=fake_cls)
        self.assertIs(loaded, fake_model)

    def test_falls_back_to_local_cache_when_online_fails(self):
        cached_model = Mock()
        calls = []

        def fake_cls(model_name, local_files_only=False):
            calls.append((model_name, local_files_only))
            if not local_files_only:
                raise OSError("DNS lookup failed for huggingface.co")
            return cached_model

        loaded = load_sentence_transformer(DEFAULT_MODEL_NAME, model_cls=fake_cls)
        self.assertIs(loaded, cached_model)
        self.assertEqual(
            calls,
            [(DEFAULT_MODEL_NAME, False), (DEFAULT_MODEL_NAME, True)],
        )

    def test_default_model_name_is_multilingual_minilm(self):
        self.assertEqual(DEFAULT_MODEL_NAME, "paraphrase-multilingual-MiniLM-L12-v2")

    def test_fails_gracefully_when_neither_online_nor_local_cache_works(self):
        def fake_cls(model_name, local_files_only=False):
            if not local_files_only:
                raise OSError("Network unreachable")
            raise OSError("LocalEntryNotFoundError: cannot find the requested files")

        with self.assertRaises(ModelLoadError) as ctx:
            load_sentence_transformer(DEFAULT_MODEL_NAME, model_cls=fake_cls)

        msg = str(ctx.exception).lower()
        self.assertIn(DEFAULT_MODEL_NAME.lower(), msg)
        self.assertIn("internet", msg)
        self.assertIn("cached", msg)

    def test_corrupted_local_cache_produces_actionable_error(self):
        def fake_cls(model_name, local_files_only=False):
            if not local_files_only:
                raise RuntimeError("Hub unavailable")
            raise ValueError("Error loading safetensors weight: corrupted file")

        with self.assertRaises(ModelLoadError) as ctx:
            load_sentence_transformer(DEFAULT_MODEL_NAME, model_cls=fake_cls)

        msg = str(ctx.exception).lower()
        self.assertIn("corrupt", msg)
        self.assertIn(DEFAULT_MODEL_NAME.lower(), msg)

    def test_memory_error_stops_immediately_without_cache_retry(self):
        calls = []

        def fake_cls(model_name, local_files_only=False):
            calls.append(local_files_only)
            raise MemoryError("Unable to allocate tensor")

        with self.assertRaises(ModelLoadError) as ctx:
            load_sentence_transformer(DEFAULT_MODEL_NAME, model_cls=fake_cls)

        self.assertEqual(calls, [False])
        self.assertIn("memory", str(ctx.exception).lower())

    def test_unrelated_programming_error_is_not_masked(self):
        def buggy_cls(model_name, local_files_only=False):
            raise TypeError("Unexpected developer bug")

        with self.assertRaises(TypeError):
            load_sentence_transformer(DEFAULT_MODEL_NAME, model_cls=buggy_cls)


class TestAppModelLifecycleIntegration(unittest.TestCase):
    """Streamlit AppTest checks for lazy loading, caching, navigation, and error UI."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_app_starts_and_navigates_when_model_is_unavailable(self):
        with patch(
            "model_utils.SentenceTransformer",
            side_effect=OSError("Offline and uncached"),
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertEqual(
                list(at.radio[0].options),
                ["CSV Spreadsheet", "PDF Document", "Manual Text"],
            )

            # Navigation across input channels stays functional
            at.radio[0].set_value("PDF Document")
            at.run()
            self.assertEqual(list(at.exception), [])
            self.assertEqual(len(at.get("file_uploader")), 1)

            at.radio[0].set_value("Manual Text")
            at.run()
            self.assertEqual(list(at.exception), [])
            self.assertEqual(len(at.get("text_area")), 1)

            at.radio[0].set_value("CSV Spreadsheet")
            at.run()
            self.assertEqual(list(at.exception), [])
            self.assertEqual(len(at.get("file_uploader")), 1)

    def test_analysis_stops_gracefully_on_model_failure_and_recovers_later(self):
        fake_model = Mock()
        fake_model.encode.return_value = [
            [1.0, 0.0, 0.0],
            [0.98, 0.02, 0.0],
        ]
        should_fail = {"value": True}

        def dynamic_loader(model_name, local_files_only=False):
            if should_fail["value"]:
                raise OSError("Offline")
            return fake_model

        with patch("model_utils.SentenceTransformer", side_effect=dynamic_loader), patch(
            "deep_translator.GoogleTranslator.translate", side_effect=lambda x: x
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value(
                "First synthetic sentence.\nSecond synthetic sentence."
            )
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            # No unhandled exception traceback; clear error shown; no stale results
            self.assertEqual(list(at.exception), [])
            self.assertTrue(len(at.error) >= 1)
            self.assertIn(DEFAULT_MODEL_NAME, at.error[0].value)
            self.assertIsNone(at.session_state["similarity_matrix"])

            # Recovery: once model becomes available, failed load was NOT cached permanently
            should_fail["value"] = False
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertIsNotNone(at.session_state["similarity_matrix"])
            self.assertEqual(len(at.tabs), 4)

    def test_successful_model_is_cached_across_reruns_without_reinit(self):
        fake_model = Mock()
        fake_model.encode.return_value = [
            [1.0, 0.0, 0.0],
            [0.99, 0.01, 0.0],
        ]
        init_calls = []

        def counting_loader(model_name, local_files_only=False):
            init_calls.append((model_name, local_files_only))
            return fake_model

        with patch("model_utils.SentenceTransformer", side_effect=counting_loader), patch(
            "deep_translator.GoogleTranslator.translate", side_effect=lambda x: x
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            # Not loaded eagerly at startup
            self.assertEqual(len(init_calls), 0)

            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value(
                "First synthetic sentence.\nSecond synthetic sentence."
            )
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()
            self.assertEqual(len(init_calls), 1)
            self.assertEqual(list(at.exception), [])

            # Threshold slider rerun in Advanced Settings must reuse cached model without re-initializing
            next(b for b in at.button if b.label == "Advanced Settings").click()
            at.run()
            at.slider[0].set_value(0.85)
            at.run()
            self.assertEqual(len(init_calls), 1)
            self.assertEqual(list(at.exception), [])

            # Returning to Find Duplicates & re-running also reuses cached model
            next(b for b in at.button if b.label == "DupDetector AI").click()
            at.run()
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()
            self.assertEqual(len(init_calls), 1)
            self.assertEqual(list(at.exception), [])

    def test_app_py_has_no_eager_top_level_model_load(self):
        source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("model = load_transformer_model()\n\n# 3.", source)
        self.assertIn("from model_utils import", source)
        self.assertIn("ModelLoadError", source)
        self.assertIn("clear_analysis_state()", source)


if __name__ == "__main__":
    unittest.main()
