"""Focused unit and AppTest tests for T-12D pipeline reliability improvements."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline_utils import PipelineExecutionError, run_analysis_pipeline
from translation_utils import STATUS_TRANSLATED, TranslationResult, TranslationSummary


APP_PATH = str(REPO_ROOT / "app.py")


def _identity(value):
    return value


def _ok_encode(texts):
    return np.array([[1.0, 0.0] for _ in texts], dtype=float)


def _ok_similarity(embeddings):
    n = len(embeddings)
    return np.ones((n, n), dtype=float)


class TestEmbeddingValidation(unittest.TestCase):
    """Verify embedding exception handling and output shape/finiteness checks."""

    def test_embedding_memory_and_runtime_errors_raise_with_cause(self):
        for exc_cls in (MemoryError, RuntimeError, ValueError):
            with self.subTest(exc_cls=exc_cls):
                cause = exc_cls("embedding failure")
                with self.assertRaises(PipelineExecutionError) as ctx:
                    run_analysis_pipeline(
                        records=["Alpha record", "Beta record"],
                        translate_fn=_identity,
                        clean_fn=str.lower,
                        encode_fn=Mock(side_effect=cause),
                        similarity_fn=_ok_similarity,
                        keyword_fn=lambda t: ["kw"],
                    )
                self.assertIs(ctx.exception.__cause__, cause)

    def test_invalid_embedding_dimensions_and_non_finite_values_rejected(self):
        bad_outputs = [
            None,
            [1.0, 2.0],  # 1D instead of 2D
            [[1.0, 0.0]],  # 1 row for 2 records
            [[], []],  # 0 embedding dims
            [[float("nan"), 0.0], [1.0, 0.0]],
            [[float("inf"), 0.0], [1.0, 0.0]],
        ]
        for bad in bad_outputs:
            with self.subTest(bad=bad):
                with self.assertRaises(PipelineExecutionError):
                    run_analysis_pipeline(
                        records=["Alpha record", "Beta record"],
                        translate_fn=_identity,
                        clean_fn=str.lower,
                        encode_fn=lambda texts, out=bad: out,
                        similarity_fn=_ok_similarity,
                        keyword_fn=lambda t: ["kw"],
                    )


class TestSimilarityValidation(unittest.TestCase):
    """Verify similarity exception handling, shape, finiteness, and bounds checks."""

    def test_similarity_exceptions_raise_pipeline_error_with_cause(self):
        for exc_cls in (MemoryError, ValueError, RuntimeError):
            with self.subTest(exc_cls=exc_cls):
                cause = exc_cls("similarity failure")
                with self.assertRaises(PipelineExecutionError) as ctx:
                    run_analysis_pipeline(
                        records=["Alpha record", "Beta record"],
                        translate_fn=_identity,
                        clean_fn=str.lower,
                        encode_fn=_ok_encode,
                        similarity_fn=Mock(side_effect=cause),
                        keyword_fn=lambda t: ["kw"],
                    )
                self.assertIs(ctx.exception.__cause__, cause)

    def test_invalid_similarity_shape_rejected(self):
        bad_shapes = [
            None,
            [1.0, 0.5],  # 1D
            [[1.0]],  # (1, 1) for 2 records
            [[1.0, 0.5, 0.2], [0.5, 1.0, 0.2]],  # (2, 3) non-square
        ]
        for bad in bad_shapes:
            with self.subTest(bad=bad):
                with self.assertRaises(PipelineExecutionError):
                    run_analysis_pipeline(
                        records=["Alpha record", "Beta record"],
                        translate_fn=_identity,
                        clean_fn=str.lower,
                        encode_fn=_ok_encode,
                        similarity_fn=lambda emb, out=bad: out,
                        keyword_fn=lambda t: ["kw"],
                    )

    def test_similarity_nan_and_infinity_rejected(self):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_val=bad_val):
                matrix = np.array([[1.0, bad_val], [bad_val, 1.0]])
                with self.assertRaises(PipelineExecutionError):
                    run_analysis_pipeline(
                        records=["Alpha record", "Beta record"],
                        translate_fn=_identity,
                        clean_fn=str.lower,
                        encode_fn=_ok_encode,
                        similarity_fn=lambda emb, m=matrix: m,
                        keyword_fn=lambda t: ["kw"],
                    )

    def test_minor_float_overshoot_clamped_and_material_out_of_range_rejected(self):
        overshoot_matrix = np.array([[1.0000002, -1.0000002], [-1.0000002, 1.0]])
        result = run_analysis_pipeline(
            records=["Alpha record", "Beta record"],
            translate_fn=_identity,
            clean_fn=str.lower,
            encode_fn=_ok_encode,
            similarity_fn=lambda emb: overshoot_matrix,
            keyword_fn=lambda t: ["kw"],
        )
        sim = result["similarity_matrix"]
        self.assertLessEqual(float(sim.max()), 1.0)
        self.assertGreaterEqual(float(sim.min()), -1.0)

        for invalid_matrix in (
            np.array([[1.0, 1.05], [1.05, 1.0]]),
            np.array([[1.0, -1.05], [-1.05, 1.0]]),
        ):
            with self.subTest(invalid=invalid_matrix.tolist()):
                with self.assertRaises(PipelineExecutionError):
                    run_analysis_pipeline(
                        records=["Alpha record", "Beta record"],
                        translate_fn=_identity,
                        clean_fn=str.lower,
                        encode_fn=_ok_encode,
                        similarity_fn=lambda emb, m=invalid_matrix: m,
                        keyword_fn=lambda t: ["kw"],
                    )


class TestYakeAndTranslationAlignment(unittest.TestCase):
    """Verify YAKE error isolation and translation batch alignment validation."""

    def test_yake_failure_on_one_record_degrades_to_empty_list_preserving_others(self):
        def flaky_kw(text):
            if "broken" in text:
                raise ValueError("YAKE failure on edge text")
            return [text.split()[0], "shared"]

        result = run_analysis_pipeline(
            records=["First valid", "Broken edge", "Third valid"],
            translate_fn=_identity,
            clean_fn=str.lower,
            encode_fn=_ok_encode,
            similarity_fn=_ok_similarity,
            keyword_fn=flaky_kw,
        )
        self.assertEqual(
            result["keywords"],
            {0: ["first", "shared"], 1: [], 2: ["third", "shared"]},
        )

    def test_unrelated_programming_error_in_keyword_fn_not_hidden(self):
        with self.assertRaises(KeyError):
            run_analysis_pipeline(
                records=["First valid"],
                translate_fn=_identity,
                clean_fn=str.lower,
                encode_fn=_ok_encode,
                similarity_fn=_ok_similarity,
                keyword_fn=Mock(side_effect=KeyError("bug")),
            )

    def test_translation_result_count_mismatch_raises_pipeline_error(self):
        mismatched_summary = TranslationSummary(
            total=1,
            translated_count=1,
            skipped_count=0,
            fallback_count=0,
            failure_reasons={},
            results=[
                TranslationResult(
                    index=0,
                    original_text="Alpha record",
                    translated_text="Alpha record",
                    status=STATUS_TRANSLATED,
                    was_skipped=False,
                    used_fallback=False,
                )
            ],
        )
        with self.assertRaises(PipelineExecutionError):
            run_analysis_pipeline(
                records=["Alpha record", "Beta record"],
                translate_fn=None,
                clean_fn=str.lower,
                encode_fn=_ok_encode,
                similarity_fn=_ok_similarity,
                keyword_fn=lambda t: ["kw"],
                batch_translate_fn=lambda recs: mismatched_summary,
            )


class TestDeterministicUiAndStaleStateClearing(unittest.TestCase):
    """Verify deterministic keywords/overlaps and stale-result clearing across runs."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_deterministic_keyword_and_overlap_ordering_in_rendered_ui(self):
        fake_model = Mock()
        fake_model.encode.return_value = np.array([[1.0, 0.0], [0.99, 0.01]])
        fake_extractor = Mock()
        fake_extractor.extract_keywords.side_effect = [
            [("zebra", 0.1), ("alpha", 0.2), ("middle", 0.3)],
            [("alpha", 0.1), ("beta", 0.2), ("gamma", 0.3)],
        ]

        with patch("model_utils.SentenceTransformer", return_value=fake_model), patch(
            "yake.KeywordExtractor",
            return_value=fake_extractor,
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            at.slider[0].set_value(0.50)
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value(
                "Zebra alpha shared word\nAlpha beta shared word"
            )
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            md_all = "\n".join(m.value for m in at.markdown)
            # Preserves YAKE order: #zebra before #alpha before #middle before #beta before #gamma
            idx_zebra = md_all.index("#zebra")
            idx_alpha = md_all.index("#alpha")
            idx_middle = md_all.index("#middle")
            idx_beta = md_all.index("#beta")
            idx_gamma = md_all.index("#gamma")
            self.assertLess(idx_zebra, idx_alpha)
            self.assertLess(idx_alpha, idx_middle)
            self.assertLess(idx_middle, idx_beta)
            self.assertLess(idx_beta, idx_gamma)

            # Overlap tokens sorted alphabetically: "alpha, shared, word"
            self.assertIn("alpha, shared, word", md_all)

    def test_stale_results_cleared_on_empty_and_failed_subsequent_runs(self):
        fake_model = Mock()
        fake_model.encode.side_effect = [
            np.array([[1.0, 0.0], [0.99, 0.01]]),
            RuntimeError("Simulated encode failure"),
        ]

        with patch("model_utils.SentenceTransformer", return_value=fake_model):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            # Run 1: valid execution populates results
            at.text_area[0].set_value(
                "Sunny warm weather today\nBright sunny warm weather"
            )
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()
            self.assertEqual(list(at.exception), [])
            self.assertIsNotNone(at.session_state["similarity_matrix"])
            self.assertEqual(len(at.tabs), 4)

            # Run 2: empty input clears stale results
            next(b for b in at.button if b.label == "DupDetector AI").click()
            at.run()
            at.text_area[0].set_value("")
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()
            self.assertEqual(list(at.exception), [])
            self.assertIsNone(at.session_state["similarity_matrix"])
            self.assertIsNone(at.session_state["original_data"])
            self.assertEqual(len(at.tabs), 0)
            self.assertTrue(len(at.warning) >= 1)

            # Re-populate Run 3 (reuse fake_model? Need another return value -> set side_effect)
            fake_model.encode.side_effect = [
                np.array([[1.0, 0.0], [0.99, 0.01]]),
                RuntimeError("Simulated encode failure"),
            ]
            at.text_area[0].set_value(
                "Sunny warm weather today\nBright sunny warm weather"
            )
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()
            self.assertIsNotNone(at.session_state["similarity_matrix"])

            # Run 4: embedding runtime error clears stale results and shows error
            next(b for b in at.button if b.label == "DupDetector AI").click()
            at.run()
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()
            self.assertEqual(list(at.exception), [])
            self.assertIsNone(at.session_state["similarity_matrix"])
            self.assertEqual(len(at.tabs), 0)
            self.assertTrue(len(at.error) >= 1)
            self.assertIn("Failed to generate semantic embeddings", at.error[0].value)


if __name__ == "__main__":
    unittest.main()
