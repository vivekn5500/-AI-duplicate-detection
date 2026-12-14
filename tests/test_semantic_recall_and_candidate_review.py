"""Focused regression tests for T-17 semantic recall and bounded candidate review."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_matching import (
    analyze_pair,
    compute_alternative_similarity,
    devanagari_to_latin,
    normalize_domain_terminology,
)
from pipeline_utils import (
    compute_connected_clusters,
    extract_semantic_candidate_review_pairs,
    extract_threshold_pairs,
    run_analysis_pipeline,
)
from text_utils import clean_text

APP_PATH = str(REPO_ROOT / "app.py")


class TestDomainNormalizationAndPrivativeContinuity(unittest.TestCase):
    """Verify conservative domain normalization and privative continuity fixes."""

    def test_privative_continuity_not_penalized(self):
        res = analyze_pair(
            "Every refrigerated truck uploaded continuous temperature telemetry without data gaps.",
            "All refrigerated transport units streamed uninterrupted telemetry logs.",
            semantic_score=0.7656,
        )
        self.assertEqual(res.detected_signals, ())
        self.assertGreaterEqual(res.hybrid_score, 0.75)

    def test_domain_terminology_normalization_conservative_and_effective(self):
        self.assertEqual(
            normalize_domain_terminology("CI runs sanity checks for each PR."),
            "continuous integration runs sanity checks for each pull request.",
        )
        self.assertEqual(
            normalize_domain_terminology("The payment microservice timed out."),
            "The payment service timed out.",
        )
        # With normalized semantic score and zero conflicts, hybrid_score uses max(raw, norm)
        res = analyze_pair(
            "The payment microservice timed out.",
            "Latency caused a timeout in the billing payment service.",
            semantic_score=0.7486,
            normalized_semantic_score=0.8161,
        )
        self.assertGreaterEqual(res.hybrid_score, 0.75)
        self.assertFalse(res.candidate_review_recommended)

        # With a critical conflict, normalized score must NOT rescue a negative pair
        conflict = analyze_pair(
            "The payment microservice is enabled.",
            "The payment service is disabled.",
            semantic_score=0.88,
            normalized_semantic_score=0.95,
        )
        self.assertLess(conflict.hybrid_score, 0.75)
        self.assertFalse(conflict.candidate_review_recommended)


class TestBoundedCandidateReviewAndFalsePositiveProtection(unittest.TestCase):
    """Verify alternative similarity signals and strict FP protection in candidate review."""

    def test_devanagari_transliteration_aligns_loanwords(self):
        latin = devanagari_to_latin("ऑनलाइन पेमेंट सर्व्हर")
        self.assertIn("lain", latin)
        self.assertIn("pement", latin)
        self.assertIn("sarvhar", latin)
        tri, _, _ = compute_alternative_similarity(
            "ऑनलाइन पेमेंट सर्व्हर",
            "online payment server",
        )
        self.assertGreater(tri, 0.08)

    def test_resolved_candidate_review_examples_surfaced(self):
        # 1) Borderline semantic paraphrase (0.60 <= hyb < 0.75, zero signals)
        r_para = analyze_pair(
            "Automated smoke tests run on every pull request prior to merging into the release branch.",
            "Before code is merged into the release branch, CI triggers automated sanity checks for each PR.",
            semantic_score=0.4752,
            normalized_semantic_score=0.6113,
        )
        self.assertLess(r_para.hybrid_score, 0.75)
        self.assertTrue(r_para.candidate_review_recommended)

        # 2) Moderate EN-MR semantic match corroborated by cross-script/concept overlap
        r_ml = analyze_pair(
            "तांत्रिक बिघाडामुळे ऑनलाइन पेमेंट सेवा तात्पुरती बंद आहे.",
            "The online payment service is temporarily unavailable due to a technical fault.",
            semantic_score=0.4807,
        )
        self.assertLess(r_ml.hybrid_score, 0.75)
        self.assertTrue(r_ml.candidate_review_recommended)

        # 3) Short Hindi paraphrase with distinct lexical terms sharing business concepts
        r_short = analyze_pair(
            "बिल भुगतान लंबित",
            "चालान पेमेंट बाकी है",
            semantic_score=0.2224,
        )
        self.assertLess(r_short.hybrid_score, 0.75)
        self.assertTrue(r_short.candidate_review_recommended)

    def test_genuinely_different_pairs_excluded_from_confirmed_and_candidate_review(self):
        negative_cases = [
            ("स्टॉक उपलब्ध आहे", "स्टॉक संपला आहे", 0.4672),
            (
                "तात्पुरत्या कर्मचाऱ्यांना विमा संरक्षण योजनेत समाविष्ट केले आहे.",
                "तात्पुरत्या कर्मचाऱ्यांना विमा संरक्षण योजनेतून वगळण्यात आले आहे.",
                0.4565,
            ),
            (
                "Invoice INV-2026-4108 approved for INR 125,000.",
                "Invoice INV-2026-4109 approved for INR 125,000.",
                0.99,
            ),
            (
                "The supplier requested payment from Finance.",
                "Finance requested payment from the supplier.",
                0.98,
            ),
            (
                "PostgreSQL vacuuming reclaims dead tuples in updated tables.",
                "Sourdough starters require regular feeding with flour and water.",
                0.10,
            ),
        ]
        for text_a, text_b, sim in negative_cases:
            with self.subTest(text_a=text_a):
                res = analyze_pair(text_a, text_b, semantic_score=sim)
                self.assertLess(res.hybrid_score, 0.75)
                self.assertFalse(res.candidate_review_recommended)

    def test_keyword_overlap_alone_cannot_promote_to_confirmed_match(self):
        # Even with 100% concept overlap, low embedding similarity stays < 0.75 (never auto-merged)
        tri, co, _ = compute_alternative_similarity("बिल भुगतान लंबित", "चालान पेमेंट बाकी है")
        self.assertGreaterEqual(co, 0.60)
        res = analyze_pair("बिल भुगतान लंबित", "चालान पेमेंट बाकी है", semantic_score=0.22)
        self.assertLess(res.hybrid_score, 0.75)
        self.assertTrue(res.candidate_review_recommended)


class TestPipelineAndUiCandidateReviewSeparation(unittest.TestCase):
    """Verify candidate review stays separate from clusters, graph, and KPIs."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_pipeline_and_app_separate_candidate_review_from_confirmed_matches(self):
        # Pair (0, 1): exact duplicate -> cos=1.0, confirmed match & cluster
        # Pair (2, 3): borderline paraphrase -> cos=0.66, candidate review ONLY (not clustered/counted)
        v_dup = np.array([1.0, 0.0, 0.0], dtype=float)
        v_cand_a = np.array([0.0, 1.0, 0.0], dtype=float)
        v_cand_b = np.array([0.0, 0.66, np.sqrt(1.0 - 0.66**2)], dtype=float)
        embeddings = np.vstack([v_dup, v_dup, v_cand_a, v_cand_b])

        class FakeModel:
            def encode(self, texts):
                if len(texts) == 4:
                    return embeddings
                return embeddings[: len(texts)]

        records = [
            "Monthly audit completed.",
            "Monthly audit completed.",
            "Please compress large log archives before uploading.",
            "Support portal attachments with log files should be zipped prior to upload.",
        ]

        res = run_analysis_pipeline(
            records=records,
            translate_fn=lambda x: x,
            clean_fn=clean_text,
            encode_fn=FakeModel().encode,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [],
        )
        hyb = res["hybrid_matrix"]
        self.assertEqual(compute_connected_clusters(hyb, 0.75), [[0, 1]])
        self.assertEqual(len(extract_threshold_pairs(hyb, 0.75)), 1)
        cands = extract_semantic_candidate_review_pairs(
            res["similarity_matrix"], hyb, res["pair_analyses"], 0.75
        )
        self.assertEqual(len(cands), 1)
        self.assertEqual((cands[0]["i"], cands[0]["j"]), (2, 3))

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value("\n".join(records))
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            md = "\n".join(m.value for m in at.markdown)
            # KPI reflects ONLY confirmed match (1 match, 1 cluster), NOT candidate review
            self.assertIn('<div class="kpi-value">1</div>', md)
            self.assertIn("CONFIRMED DUPLICATE (1.00)", md)
            self.assertIn("Potential Matches &mdash; Human Review", md)
            self.assertIn("CANDIDATE REVIEW (0.66)", md)


if __name__ == "__main__":
    unittest.main()
