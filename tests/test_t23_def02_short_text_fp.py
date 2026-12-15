"""Focused regression tests for T-23 DEF-02: short-text false positives & uncertainty wording."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

PROJECT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = str(PROJECT_DIR / "app.py")

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from hybrid_matching import analyze_pair
from model_utils import DEFAULT_MODEL_NAME, ModelLoadError, load_sentence_transformer


class TestDef02ShortTextFalsePositives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.real_model = load_sentence_transformer(
                DEFAULT_MODEL_NAME,
                model_cls=lambda name, local_files_only=False: __import__(
                    "sentence_transformers"
                ).SentenceTransformer(name, local_files_only=True),
            )
        except ModelLoadError:
            cls.real_model = None

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(PROJECT_DIR)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def _cosine(self, text_a, text_b):
        embs = self.real_model.encode([text_a, text_b])
        embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
        return float(np.dot(embs[0], embs[1]))

    def test_unrelated_short_labeled_and_numbered_entries_blocked_below_threshold(self):
        """Short templated negatives (including DEF-02 pair) must not pass 0.75 unflagged."""
        negative_cases = [
            ("Alpha unique entry one", "Beta unique entry two", 0.77, {"identifier_difference", "numeric_difference"}),
            ("Invoice one", "Invoice two", 0.76, {"numeric_difference"}),
            ("Phase one complete", "Phase two complete", 0.89, {"numeric_difference"}),
            ("Item A", "Item B", 0.89, {"identifier_difference"}),
            ("Test entry A", "Test entry B", 0.93, {"identifier_difference"}),
            ("Customer record alpha", "Customer record beta", 0.83, {"identifier_difference"}),
            ("प्रथम चरण पूर्ण झाला", "दुसरा चरण पूर्ण झाला", 0.81, {"numeric_difference"}),
            ("अहवाल एक सादर केला", "अहवाल दोन सादर केला", 0.80, {"numeric_difference"}),
        ]
        for a, b, sim, expected_types in negative_cases:
            with self.subTest(a=a, b=b):
                score = self._cosine(a, b) if self.real_model is not None else sim
                res = analyze_pair(a, b, semantic_score=score)
                actual_types = {s.signal_type for s in res.detected_signals}
                self.assertTrue(expected_types.issubset(actual_types), f"{a!r} vs {b!r}: {actual_types}")
                self.assertLess(res.hybrid_score, 0.75)

    def test_genuine_duplicates_paraphrases_and_multilingual_remain_unpenalized(self):
        """Single-sided 'one', Step/Note markers, Hindi temporal 'पहले', and EN-HI equivalents stay safe."""
        safe_cases = [
            ("Quarterly budget report", "Quarterly budget report", 1.0),
            ("Restart one server", "Restart a server", 0.91),
            ("Upload the file", "Upload a file", 0.98),
            ("Quarterly budget report", "Quarterly budget summary report", 0.94),
            ("Monthly office electricity bill payment completed", "मासिक कार्यालय बिजली बिल भुगतान पूरा हुआ", 0.94),
            ("Alpha release notes published", "Initial release notes published", 0.86),
            ("Step 1: Verify the server backup in Pune.", "Note 3: Confirm server backup at the Pune facility.", 0.84),
            ("भुगतान होने से पहले जांच करें", "दूसरा चरण जांच करें", 0.62),
        ]
        for a, b, sim in safe_cases:
            with self.subTest(a=a, b=b):
                res = analyze_pair(a, b, semantic_score=sim)
                if a == "भुगतान होने से पहले जांच करें":
                    self.assertNotIn("numeric_difference", {s.signal_type for s in res.detected_signals})
                else:
                    self.assertEqual(res.detected_signals, ())
                    self.assertGreaterEqual(res.hybrid_score, sim)

    def test_manual_workflow_blocks_def02_pair_and_shows_borderline_uncertainty_on_unconflicted_low_match(self):
        """AppTest verifies DEF-02 pair moves to Critical Differences and borderline 0.78 match communicates uncertainty."""
        embs = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.77, np.sqrt(1 - 0.77**2), 0.0],
                [0.0, 0.0, 1.0],
                [0.0, np.sqrt(1 - 0.78**2), 0.78],
            ],
            dtype=float,
        )

        class FakeModel:
            def encode(self, texts):
                return embs

        manual_text = "\n".join(
            [
                "Alpha unique entry one",
                "Beta unique entry two",
                "Quarterly budget review document",
                "Quarterly financial budget summary file",
            ]
        )
        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value(manual_text)
            at.run()
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertEqual(
                [t.label for t in at.tabs],
                [
                    "Confirmed Duplicates (1)",
                    "Potential Matches (0)",
                    "Critical Differences (1)",
                    "Advanced Analysis",
                ],
            )
            md = "\n".join(m.value for m in at.markdown)
            # DEF-02 pair is blocked in Critical Differences, not Confirmed Duplicates
            self.assertIn("Borderline match above 0.75 cutoff (below 0.85 high-confidence band)", md)
            self.assertIn("identifier_difference", md)
            self.assertIn("numeric_difference", md)


if __name__ == "__main__":
    unittest.main()
