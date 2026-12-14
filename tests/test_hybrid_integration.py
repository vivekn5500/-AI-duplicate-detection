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
from hybrid_matching import (
    HybridMatchingError,
    analyze_pair,
    compare_record_features,
    compute_feature_adjustment_summary,
    extract_record_features,
)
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
            self.assertEqual(at.session_state["threshold"], 0.75)

            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value(records_text)
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertEqual(loaded_models, [(DEFAULT_MODEL_NAME, False)])
            self.assertEqual(DEFAULT_MODEL_NAME, "paraphrase-multilingual-MiniLM-L12-v2")

            md = "\n".join(m.value for m in at.markdown)
            # Only exact duplicate (0,1) and conflict-free near match (4,5) match at 0.75; (2,3) blocked!
            self.assertIn("Confirmed Duplicate Pairs", md)
            self.assertIn("In 2 duplicate group(s) (&ge; 0.75)", md)
            self.assertIn('<div class="kpi-value">2</div>', md)
            self.assertIn("CONFIRMED DUPLICATE (1.00)", md)
            self.assertIn("Exact Match", md)
            self.assertIn("CRITICAL DIFFERENCE", md)
            self.assertIn("numeric_difference", md)
            self.assertIn("Semantic Similarity:</strong> 0.93", md)
            self.assertIn("Human Review:</strong>", md)

            # Tab 4 retains raw semantic cosine scores (0.93 for salary conflict)
            df = at.dataframe[0].value
            self.assertAlmostEqual(float(df.iloc[2, 3]), 0.93, places=2)

            # Empty submission clears hybrid_matrix and pair_analyses cleanly
            next(b for b in at.button if b.label == "DupDetector AI").click()
            at.run()
            at.text_area[0].set_value("")
            next(b for b in at.button if b.label == "Find Duplicates").click()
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
            at.radio[0].set_value("Manual Text")
            at.run()
            sample = "\n".join(
                [
                    "कृपया बैठक से पहले सभी दस्तावेज़ अपलोड करें।",
                    "Please upload all documents before the meeting.",
                    "Annual compensation for Backend Engineer is USD 110,000.",
                    "Annual compensation for Backend Engineer is USD 145,000.",
                ]
            )
            at.text_area[0].set_value(sample)
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertIsNotNone(at.session_state["hybrid_matrix"])
            # Cross-lingual Hindi-English equivalent clusters together; USD 110k vs 145k does not
            hyb = at.session_state["hybrid_matrix"]
            self.assertEqual(compute_connected_clusters(hyb, 0.75), [[0, 1]])

    def test_float32_overshoot_clamped_and_light_summary_matches_full(self):
        # Tiny float32 dot-product overshoot (1.0000005 / -1.0000005) must clamp safely
        res_hi = analyze_pair("Alpha service active.", "Alpha service active.", semantic_score=1.0000005)
        self.assertEqual(res_hi.semantic_score, 1.0)
        self.assertEqual(res_hi.hybrid_score, 1.0)

        res_lo = analyze_pair("Alpha topic", "Beta topic", semantic_score=-1.0000005)
        self.assertEqual(res_lo.semantic_score, -1.0)

        with self.assertRaises(HybridMatchingError):
            analyze_pair("Alpha topic", "Beta topic", semantic_score=1.01)

        sample_texts = [
            "PO-4418 issued to Northwind Supply on 2026-03-31 for USD 110,000.",
            "PO-4920 issued to BluePeak Supply on April 15, 2026 for USD 145,000.",
            "Return policy lasts fourteen days in Pune.",
            "Return window is two weeks at Pune branch.",
            "The application is approved for deployment.",
            "The application is not approved for deployment.",
        ]
        feats = [extract_record_features(t) for t in sample_texts]
        for i in range(len(feats)):
            for j in range(i + 1, len(feats)):
                signals, anchors = compare_record_features(feats[i], feats[j])
                penalty, has_anchors, has_signals = compute_feature_adjustment_summary(feats[i], feats[j])
                expected_penalty = min(0.55, sum(s.penalty for s in signals)) if signals else 0.0
                self.assertAlmostEqual(penalty, expected_penalty, places=9)
                self.assertEqual(has_anchors, bool(anchors) and not bool(signals))
                self.assertEqual(has_signals, bool(signals))

    def test_large_batch_sparse_metadata_preserves_exact_hybrid_matrix(self):
        # N=160 (>150 large-dataset cutoff): unrelated low-similarity pairs keep exact hybrid_matrix scores
        # without allocating full pair_analyses metadata unless actionable (>=0.55)
        n = 160
        records = [f"Order #{1000 + i} for USD {500 + i} in Pune." for i in range(n)]
        rng = np.random.default_rng(7)
        vecs = rng.normal(size=(n, 8)).astype(float)
        # Force pair (0, 1) to high semantic similarity (salary/ID conflict) and (2, 3) identical low orthogonal noise
        vecs[0] = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=float)
        vecs[1] = np.array([0.92, np.sqrt(1 - 0.92**2), 0, 0, 0, 0, 0, 0], dtype=float)
        vecs[2] = np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=float)
        vecs[3] = np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=float)

        result = run_analysis_pipeline(
            records=records,
            translate_fn=lambda x: x,
            clean_fn=clean_text,
            encode_fn=lambda texts: vecs,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [],
        )
        hyb = result["hybrid_matrix"]
        self.assertLess(float(hyb[0, 1]), 0.75)
        self.assertIn((0, 1), result["pair_analyses"])
        # Exact mathematical parity with standalone analyze_pair for low-similarity pair (2, 3)
        expected_23 = analyze_pair(records[2], records[3], float(result["similarity_matrix"][2, 3])).hybrid_score
        self.assertAlmostEqual(float(hyb[2, 3]), expected_23, places=9)

    def test_oversized_manual_input_clears_state_without_empty_warning(self):
        fake_model = Mock()
        fake_model.encode.return_value = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float)

        with patch("model_utils.SentenceTransformer", return_value=fake_model):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value("Alpha item\nAlpha item")
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()
            self.assertIsNotNone(at.session_state["similarity_matrix"])

            next(b for b in at.button if b.label == "DupDetector AI").click()
            at.run()
            oversized = "\n".join(f"Line {i}" for i in range(1001))
            at.text_area[0].set_value(oversized)
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertIsNone(at.session_state["similarity_matrix"])
            self.assertIsNone(at.session_state["hybrid_matrix"])
            self.assertEqual(len(at.error), 1)
            self.assertIn("1000-record limit", at.error[0].value)
            # No misleading "No records to analyze" warning alongside limit error
            self.assertEqual(list(at.warning), [])

    def test_large_match_display_caps_without_affecting_kpi_totals(self):
        # 16 identical records produce 120 pairs (>100 display cap), KPI must still report 120 matches
        n = 16
        records = ["Identical compliance notice"] * n
        vecs = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=float), (n, 1))
        fake_model = Mock()
        fake_model.encode.return_value = vecs

        with patch("model_utils.SentenceTransformer", return_value=fake_model):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value("\n".join(records))
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            md = "\n".join(m.value for m in at.markdown)
            self.assertIn('<div class="kpi-value">120</div>', md)
            self.assertTrue(
                any("Showing first 100 of 120 confirmed duplicate pairs" in i.value for i in at.info),
                f"Expected cap notice in {[i.value for i in at.info]}",
            )


if __name__ == "__main__":
    unittest.main()
