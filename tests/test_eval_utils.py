"""Focused unit tests for T-12F-E1 shared text_utils and eval_utils."""

import ast
import os
import sys
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_utils import (
    DEFAULT_EVALUATION_THRESHOLDS,
    ConfusionCounts,
    EvaluationError,
    compute_confusion_counts,
    compute_metrics_from_counts,
    evaluate_by_category,
    evaluate_threshold,
    evaluate_threshold_sweep,
    safe_divide,
)
from text_utils import clean_text


APP_PATH = REPO_ROOT / "app.py"


class TestSharedTextCleaning(unittest.TestCase):
    """Verify clean_text() in text_utils.py preserves Unicode rules and app.py wiring."""

    def test_unicode_normalization_indic_joiners_and_empty_punctuation(self):
        self.assertEqual(clean_text(None), "")
        self.assertEqual(clean_text("--- !!! ???"), "")
        self.assertEqual(clean_text("\u200c\u200d"), "")
        self.assertEqual(clean_text("e\u0301clair cafe\u0301"), "éclair café")
        self.assertTrue(unicodedata.is_normalized("NFC", clean_text("e\u0301clair")))
        self.assertEqual(clean_text("दर्\u200dया"), "दर्\u200dया")
        self.assertEqual(clean_text("क्\u200cष"), "क्\u200cष")
        self.assertEqual(clean_text("आज मौसम बहुत सुहावना है।"), "आज मौसम बहुत सुहावना है")
        self.assertEqual(clean_text("Order #12 — café 2026!"), "order 12 café 2026")

    def test_app_imports_shared_clean_text_without_local_redefinition(self):
        source = APP_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(APP_PATH))
        local_defs = [
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "clean_text"
        ]
        self.assertEqual(local_defs, [])
        imported = [
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "text_utils"
            for alias in node.names
        ]
        self.assertEqual(imported, ["clean_text"])


class TestAppCleanTextExtractionIntegration(unittest.TestCase):
    """Verify existing Streamlit app pipeline execution remains intact after extraction."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_app_runs_analysis_with_extracted_clean_text(self):
        fake_model = Mock()
        fake_model.encode.return_value = np.array([[1.0, 0.0], [0.99, 0.01]], dtype=float)

        with patch("model_utils.SentenceTransformer", return_value=fake_model):
            at = AppTest.from_file(str(APP_PATH), default_timeout=30)
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value("Order #12 — café!\norder 12 cafe")
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertEqual(
                at.session_state["cleaned_data"],
                ["order 12 café", "order 12 cafe"],
            )


class TestEvaluationMetrics(unittest.TestCase):
    """Verify confusion counts, metric formulas, zero-denom handling, and validation."""

    def test_known_confusion_matrix_and_metrics(self):
        # At threshold 0.75 (inclusive):
        # idx 0: label=1, score=0.90 -> TP
        # idx 1: label=1, score=0.75 -> TP (exact boundary)
        # idx 2: label=1, score=0.70 -> FN
        # idx 3: label=0, score=0.80 -> FP
        # idx 4: label=0, score=0.60 -> TN
        # idx 5: label=0, score=0.74 -> TN
        labels = [1, 1, 1, 0, 0, 0]
        scores = [0.90, 0.75, 0.70, 0.80, 0.60, 0.74]

        metrics = evaluate_threshold(labels, scores, threshold=0.75)
        self.assertEqual(metrics.counts, ConfusionCounts(tp=2, fp=1, tn=2, fn=1, total=6))
        self.assertEqual(metrics.undefined_metrics, ())
        self.assertAlmostEqual(metrics.precision, 2.0 / 3.0)
        self.assertAlmostEqual(metrics.recall, 2.0 / 3.0)
        self.assertAlmostEqual(metrics.f1, 2.0 / 3.0)
        self.assertAlmostEqual(metrics.accuracy, 4.0 / 6.0)
        self.assertAlmostEqual(metrics.fpr, 1.0 / 3.0)
        self.assertAlmostEqual(metrics.fnr, 1.0 / 3.0)

    def test_inclusive_threshold_boundary_behavior(self):
        labels = [1, 0]
        scores = [0.75, 0.7499]
        metrics = evaluate_threshold(labels, scores, threshold=0.75)
        self.assertEqual(metrics.counts, ConfusionCounts(tp=1, fp=0, tn=1, fn=0, total=2))
        self.assertEqual(metrics.precision, 1.0)
        self.assertEqual(metrics.recall, 1.0)

    def test_zero_denominator_cases_return_zero_safely(self):
        self.assertEqual(safe_divide(5, 0, default=0.0), 0.0)

        # No predicted positives -> TP + FP == 0 -> precision = 0.0, f1 = 0.0
        no_pred_pos = evaluate_threshold([1, 0], [0.2, 0.3], threshold=0.75)
        self.assertEqual(no_pred_pos.precision, 0.0)
        self.assertEqual(no_pred_pos.recall, 0.0)
        self.assertEqual(no_pred_pos.f1, 0.0)
        self.assertEqual(no_pred_pos.fnr, 1.0)
        self.assertEqual(no_pred_pos.fpr, 0.0)

        # All negatives -> TP + FN == 0 -> recall = 0.0, fnr = 0.0
        all_neg = evaluate_threshold([0, 0], [0.8, 0.2], threshold=0.75)
        self.assertEqual(all_neg.recall, 0.0)
        self.assertEqual(all_neg.fnr, 0.0)
        self.assertEqual(all_neg.fpr, 0.5)

        # All positives -> FP + TN == 0 -> fpr = 0.0
        all_pos = evaluate_threshold([1, 1], [0.8, 0.9], threshold=0.75)
        self.assertEqual(all_pos.fpr, 0.0)
        self.assertEqual(all_pos.recall, 1.0)

        # Empty counts directly -> all six metrics undefined
        empty_metrics = compute_metrics_from_counts(
            ConfusionCounts(tp=0, fp=0, tn=0, fn=0, total=0),
            threshold=0.75,
        )
        self.assertEqual(empty_metrics.accuracy, 0.0)
        self.assertEqual(empty_metrics.precision, 0.0)
        self.assertEqual(empty_metrics.recall, 0.0)
        self.assertEqual(empty_metrics.f1, 0.0)
        self.assertEqual(empty_metrics.fpr, 0.0)
        self.assertEqual(empty_metrics.fnr, 0.0)
        self.assertEqual(
            empty_metrics.undefined_metrics,
            ("precision", "recall", "f1", "accuracy", "fpr", "fnr"),
        )

    def test_undefined_vs_measured_zero_metrics_distinguished(self):
        # Undefined precision (tp=0, fp=0) vs measured-zero precision (tp=0, fp=2)
        undefined_prec = compute_metrics_from_counts(
            ConfusionCounts(tp=0, fp=0, tn=2, fn=1, total=3),
            threshold=0.75,
        )
        self.assertEqual(undefined_prec.precision, 0.0)
        self.assertIn("precision", undefined_prec.undefined_metrics)
        # f1 has 2*tp + fp + fn = 1 != 0, so f1=0.0 is measured, not undefined
        self.assertEqual(undefined_prec.f1, 0.0)
        self.assertNotIn("f1", undefined_prec.undefined_metrics)

        measured_zero_prec = compute_metrics_from_counts(
            ConfusionCounts(tp=0, fp=2, tn=1, fn=1, total=4),
            threshold=0.75,
        )
        self.assertEqual(measured_zero_prec.precision, 0.0)
        self.assertEqual(measured_zero_prec.recall, 0.0)
        self.assertEqual(measured_zero_prec.f1, 0.0)
        self.assertEqual(measured_zero_prec.undefined_metrics, ())

    def test_single_polarity_categories_report_undefined_recall_fnr_or_fpr(self):
        # Negative-only category (no positive examples) -> recall & fnr undefined; fpr measured
        # Positive-only category (no negative examples) -> fpr undefined; recall & fnr measured
        labels = [0, 0, 1, 1]
        scores = [0.85, 0.20, 0.90, 0.40]
        categories = ["hard_negative", "hard_negative", "paraphrase", "paraphrase"]

        by_cat = evaluate_by_category(labels, scores, categories, threshold=0.75)

        hn = by_cat["hard_negative"]
        self.assertEqual(hn.recall, 0.0)
        self.assertEqual(hn.fnr, 0.0)
        self.assertEqual(hn.undefined_metrics, ("recall", "fnr"))
        self.assertEqual(hn.fpr, 0.5)

        para = by_cat["paraphrase"]
        self.assertEqual(para.fpr, 0.0)
        self.assertEqual(para.undefined_metrics, ("fpr",))
        self.assertEqual(para.recall, 0.5)
        self.assertEqual(para.fnr, 0.5)

    def test_invalid_confusion_counts_rejected_in_compute_metrics_from_counts(self):
        bad_inputs = (
            None,
            {"tp": 1, "fp": 0, "tn": 0, "fn": 0, "total": 1},
            (1, 0, 0, 0, 1),
            ConfusionCounts(tp=-1, fp=0, tn=1, fn=0, total=0),
            ConfusionCounts(tp=0, fp=-1, tn=1, fn=0, total=0),
            ConfusionCounts(tp=True, fp=0, tn=0, fn=0, total=1),
            ConfusionCounts(tp=1, fp=0, tn=False, fn=0, total=1),
            ConfusionCounts(tp=1.5, fp=0, tn=0, fn=0, total=1),
            ConfusionCounts(tp=1, fp=1, tn=1, fn=1, total=5),
        )
        for bad_counts in bad_inputs:
            with self.subTest(counts=bad_counts):
                with self.assertRaises(EvaluationError):
                    compute_metrics_from_counts(bad_counts, threshold=0.75)

    def test_invalid_inputs_rejected(self):
        for bad_label in (2, -1, True, False, None, "1", 1.0):
            with self.assertRaises(EvaluationError):
                compute_confusion_counts([bad_label], [0.8], threshold=0.75)

        for bad_score in (float("nan"), float("inf"), -1.1, 1.1, True, None, "0.8"):
            with self.assertRaises(EvaluationError):
                compute_confusion_counts([1], [bad_score], threshold=0.75)

        for bad_thresh in (float("nan"), float("inf"), -1.1, 1.1, True, None, "0.75"):
            with self.assertRaises(EvaluationError):
                compute_confusion_counts([1], [0.8], threshold=bad_thresh)

        with self.assertRaises(EvaluationError):
            compute_confusion_counts([], [], threshold=0.75)
        with self.assertRaises(EvaluationError):
            compute_confusion_counts([1, 0], [0.8], threshold=0.75)
        with self.assertRaises(EvaluationError):
            evaluate_by_category([1, 0], [0.8, 0.2], ["", "unrelated"], threshold=0.75)
        with self.assertRaises(EvaluationError):
            evaluate_by_category([1, 0], [0.8, 0.2], ["only_one"], threshold=0.75)
        with self.assertRaises(EvaluationError):
            evaluate_threshold_sweep([1, 0], [0.8, 0.2], thresholds=[])

    def test_category_aggregation_and_eight_threshold_sweep(self):
        self.assertEqual(
            DEFAULT_EVALUATION_THRESHOLDS,
            (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95),
        )
        labels = [1, 1, 0, 0]
        scores = [0.92, 0.72, 0.83, 0.40]
        categories = ["paraphrase", "paraphrase", "hard_negative", "unrelated"]

        by_cat = evaluate_by_category(labels, scores, categories, threshold=0.75)
        self.assertEqual(sorted(by_cat), ["hard_negative", "paraphrase", "unrelated"])
        self.assertEqual(by_cat["paraphrase"].counts, ConfusionCounts(1, 0, 0, 1, 2))
        self.assertEqual(by_cat["paraphrase"].recall, 0.5)
        self.assertEqual(by_cat["hard_negative"].counts, ConfusionCounts(0, 1, 0, 0, 1))
        self.assertEqual(by_cat["hard_negative"].fpr, 1.0)
        self.assertEqual(by_cat["unrelated"].counts, ConfusionCounts(0, 0, 1, 0, 1))
        self.assertEqual(by_cat["unrelated"].fpr, 0.0)

        sweep = evaluate_threshold_sweep(labels, scores, categories=categories)
        self.assertEqual(
            [entry.threshold for entry in sweep],
            [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
        )

        by_t = {entry.threshold: entry for entry in sweep}
        # At 0.70: 0.92 (TP), 0.72 (TP), 0.83 (FP), 0.40 (TN)
        self.assertEqual(by_t[0.70].overall.counts, ConfusionCounts(2, 1, 1, 0, 4))
        # At 0.85: 0.92 (TP), 0.72 (FN), 0.83 (TN), 0.40 (TN)
        self.assertEqual(by_t[0.85].overall.counts, ConfusionCounts(1, 0, 2, 1, 4))
        self.assertEqual(by_t[0.85].by_category["hard_negative"].fpr, 0.0)
        # At 0.95: no scores >= 0.95 -> 0 TP, 0 FP
        self.assertEqual(by_t[0.95].overall.counts, ConfusionCounts(0, 0, 2, 2, 4))


if __name__ == "__main__":
    unittest.main()
