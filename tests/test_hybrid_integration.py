"""Regression and integration tests for T-12F-G production hybrid engine."""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import fitz
import numpy as np
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from html_utils import build_match_card_html, clean_html_for_markdown
from model_utils import DEFAULT_MODEL_NAME, ModelLoadError, load_sentence_transformer
from pipeline_utils import (
    compute_connected_clusters,
    extract_conflict_review_pairs,
    extract_threshold_pairs,
    run_analysis_pipeline,
)
from text_utils import clean_text
from upload_utils import parse_csv_bytes, parse_pdf_bytes


APP_PATH = str(REPO_ROOT / "app.py")


class TestPipelineHybridIntegration(unittest.TestCase):
    """Verify pipeline_utils integrates hybrid_matching while preserving contracts."""

    def test_pipeline_preserves_semantic_matrix_and_adds_hybrid_results(self):
        records = [
            "Annual compensation for Backend Engineer is USD 110,000.",
            "Annual compensation for Backend Engineer is USD 145,000.",
            "System backup completed successfully.",
            "System backup completed successfully.",
        ]
        embeddings = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.92, np.sqrt(1.0 - 0.92**2), 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

        result = run_analysis_pipeline(
            records=records,
            translate_fn=lambda x: x,
            clean_fn=clean_text,
            encode_fn=lambda texts: embeddings,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [t.split()[0]],
        )

        # Raw semantic matrix and exact-duplicate identity preserved
        sem = result["similarity_matrix"]
        hyb = result["hybrid_matrix"]
        self.assertIsNotNone(sem)
        self.assertIsNotNone(hyb)
        self.assertAlmostEqual(float(sem[0, 1]), 0.92, places=4)
        self.assertLess(float(hyb[0, 1]), 0.75)
        self.assertAlmostEqual(float(hyb[2, 3]), 1.0, places=6)
        self.assertEqual(result["record_indices"], [0, 1, 2, 3])

        # Exact duplicate cluster survives; conflicting salary pair is separated
        clusters = compute_connected_clusters(hyb, threshold=0.75)
        self.assertEqual(clusters, [[2, 3]])
        self.assertEqual([(i, j) for i, j, _ in extract_threshold_pairs(hyb, threshold=0.75)], [(2, 3)])

        # Conflict review pairs surface the blocked high-semantic salary conflict
        blocked = extract_conflict_review_pairs(sem, hyb, result["pair_analyses"], threshold=0.75)
        self.assertEqual(len(blocked), 1)
        self.assertEqual((blocked[0]["i"], blocked[0]["j"]), (0, 1))
        self.assertGreaterEqual(blocked[0]["semantic_score"], 0.91)
        self.assertLess(blocked[0]["hybrid_score"], 0.75)
        analysis_01 = blocked[0]["analysis"]
        self.assertTrue(analysis_01["human_review_recommended"])
        self.assertEqual(analysis_01["detected_signals"][0]["signal_type"], "numeric_difference")
        self.assertTrue(any("110000 != 145000" in f for f in analysis_01["risk_flags"]))

    def test_csv_and_pdf_uploads_work_through_hybrid_pipeline(self):
        csv_bytes = (
            b"record\n"
            b"Purchase order PO-4418 issued to Northwind Supply.\n"
            b"Purchase order PO-4920 issued to Northwind Supply.\n"
            b"Purchase order PO-4418 issued to Northwind Supply.\n"
        )
        csv_records = parse_csv_bytes(csv_bytes)

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            "Deadline is March 31, 2026.\nDeadline is April 15, 2026.",
        )
        pdf_records = parse_pdf_bytes(doc.tobytes())

        csv_emb = np.array([[1.0, 0.0], [0.95, np.sqrt(1 - 0.95**2)], [1.0, 0.0]], dtype=float)
        csv_res = run_analysis_pipeline(
            records=csv_records,
            translate_fn=lambda x: x,
            clean_fn=clean_text,
            encode_fn=lambda texts: csv_emb,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [t.split()[0]],
        )
        self.assertEqual(compute_connected_clusters(csv_res["hybrid_matrix"], 0.75), [[0, 2]])
        self.assertEqual(
            csv_res["pair_analyses"][(0, 1)]["detected_signals"][0]["signal_type"],
            "identifier_difference",
        )

        pdf_emb = np.array([[1.0, 0.0], [0.97, np.sqrt(1 - 0.97**2)]], dtype=float)
        pdf_res = run_analysis_pipeline(
            records=pdf_records,
            translate_fn=lambda x: x,
            clean_fn=clean_text,
            encode_fn=lambda texts: pdf_emb,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [t.split()[0]],
        )
        self.assertEqual(compute_connected_clusters(pdf_res["hybrid_matrix"], 0.75), [])
        self.assertEqual(
            pdf_res["pair_analyses"][(0, 1)]["detected_signals"][0]["signal_type"],
            "date_difference",
        )


class TestHtmlHybridCardSafety(unittest.TestCase):
    """Verify match card hybrid details escape untrusted text while remaining backward compatible."""

    def test_omitting_hybrid_args_preserves_legacy_card_layout(self):
        html = clean_html_for_markdown(
            build_match_card_html(
                match_number=1,
                badge_style="badge-high",
                level_text="CRITICAL",
                score=0.95,
                record_a="First record",
                record_b="Second record",
                common_terms="record",
            )
        )
        self.assertNotIn("Hybrid Score:", html)
        self.assertNotIn("Human Review:", html)
        self.assertNotIn("Risk Flags:", html)

    def test_hybrid_card_renders_and_escapes_signals_and_risk_flags(self):
        html = clean_html_for_markdown(
            build_match_card_html(
                match_number=1,
                badge_style="badge-high",
                level_text="CRITICAL DIFFERENCE",
                score=0.61,
                record_a="<script>alert(1)</script> USD 110,000",
                record_b="USD 145,000",
                common_terms="usd",
                semantic_score=0.91,
                detected_signals=[
                    {
                        "signal_type": "numeric_difference",
                        "detail_a": "<110000>",
                        "detail_b": "145000",
                    }
                ],
                risk_flags=['numeric_difference: <img onerror="x"> != 145000'],
                human_review_recommended=True,
                card_prefix="Review Alert",
            )
        )
        self.assertIn("Review Alert #1", html)
        self.assertIn("CRITICAL DIFFERENCE (0.61)", html)
        self.assertIn("Hybrid Score:</strong> 0.61", html)
        self.assertIn("Semantic Similarity:</strong> 0.91", html)
        self.assertIn("Human Review:</strong>", html)
        self.assertIn("Recommended", html)
        self.assertIn("numeric_difference (&lt;110000&gt; != 145000)", html)
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img ", html)
        self.assertIn("&lt;img onerror=&quot;x&quot;&gt;", html)


class TestAppHybridIntegrationAndState(unittest.TestCase):
    """AppTest checks verifying production model default, UI output, and state cleanup."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_app_displays_hybrid_scores_conflicts_and_exact_duplicates(self):
        # Pairs:
        # 0 & 1: Exact duplicate ("Account #8831-A summary" repeated) -> cos=1.0, hyb=1.0
        # 2 & 3: Conflicting amounts ("Salary is USD 110,000" vs "Salary is USD 145,000") -> cos=0.93, hyb=0.63
        # 4 & 5: Semantic near match without conflict -> cos=0.79, hyb=0.79 (Human Review: Recommended)
        v_dup = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        v_sal_a = np.array([0.0, 1.0, 0.0, 0.0], dtype=float)
        v_sal_b = np.array([0.0, 0.93, np.sqrt(1 - 0.93**2), 0.0], dtype=float)
        v_near_a = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        v_near_b = np.array([0.0, 0.0, np.sqrt(1 - 0.79**2), 0.79], dtype=float)
        embeddings = np.vstack([v_dup, v_dup, v_sal_a, v_sal_b, v_near_a, v_near_b])

        loaded_models = []

        class FakeModel:
            def encode(self, texts):
                return embeddings

        def record_loader(model_name, local_files_only=False):
            loaded_models.append((model_name, local_files_only))
            return FakeModel()

        records_text = "\n".join(
            [
                "Account #8831-A summary",
                "Account #8831-A summary",
                "Annual salary is USD 110,000.",
                "Annual salary is USD 145,000.",
                "Meeting shifted to morning slot.",
                "Discussion moved to earlier hours.",
            ]
        )

        with patch("model_utils.SentenceTransformer", side_effect=record_loader):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            self.assertEqual(loaded_models, [])
            self.assertEqual(at.sidebar.slider[0].value, 0.75)

            at.sidebar.text_area[0].set_value(records_text)
            at.sidebar.button[0].click()
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertEqual(loaded_models, [(DEFAULT_MODEL_NAME, False)])
            self.assertEqual(DEFAULT_MODEL_NAME, "paraphrase-multilingual-MiniLM-L12-v2")

            md = "\n".join(m.value for m in at.markdown)
            # Only exact duplicate (0,1) and conflict-free near match (4,5) match at 0.75; (2,3) blocked!
            self.assertIn("Similar Matches (&ge; 0.75)", md)
            self.assertIn('<div class="kpi-value">2</div>', md)
            self.assertIn("EXACT DUPLICATE (1.00)", md)
            self.assertIn("CRITICAL DIFFERENCE", md)
            self.assertIn("numeric_difference", md)
            self.assertIn("Semantic Similarity:</strong> 0.93", md)
            self.assertIn("Human Review:</strong>", md)

            # Tab 4 retains raw semantic cosine scores (0.93 for salary conflict)
            df = at.dataframe[0].value
            self.assertAlmostEqual(float(df.iloc[2, 3]), 0.93, places=2)

            # Empty submission clears hybrid_matrix and pair_analyses cleanly
            at.sidebar.text_area[0].set_value("")
            at.sidebar.button[0].click()
            at.run()
            self.assertIsNone(at.session_state["hybrid_matrix"])
            self.assertEqual(at.session_state["pair_analyses"], {})

    def test_real_cached_multilingual_model_sample_analysis(self):
        try:
            real_model = load_sentence_transformer(
                DEFAULT_MODEL_NAME,
                model_cls=lambda name, local_files_only=False: __import__(
                    "sentence_transformers"
                ).SentenceTransformer(name, local_files_only=True),
            )
        except ModelLoadError:
            self.skipTest(f"{DEFAULT_MODEL_NAME} is not cached locally for live AppTest.")

        with patch("model_utils.SentenceTransformer", return_value=real_model):
            at = AppTest.from_file(APP_PATH, default_timeout=60)
            at.run()
            sample = "\n".join(
                [
                    "कृपया बैठक से पहले सभी दस्तावेज़ अपलोड करें।",
                    "Please upload all documents before the meeting.",
                    "Annual compensation for Backend Engineer is USD 110,000.",
                    "Annual compensation for Backend Engineer is USD 145,000.",
                ]
            )
            at.sidebar.text_area[0].set_value(sample)
            at.sidebar.button[0].click()
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertIsNotNone(at.session_state["hybrid_matrix"])
            # Cross-lingual Hindi-English equivalent clusters together; USD 110k vs 145k does not
            hyb = at.session_state["hybrid_matrix"]
            self.assertEqual(compute_connected_clusters(hyb, 0.75), [[0, 1]])


if __name__ == "__main__":
    unittest.main()
