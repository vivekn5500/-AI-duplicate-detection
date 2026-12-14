"""Focused unit and integration tests for T-12F-D threshold and severity consistency."""

import ast
import json
import os
import re
import sys
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import numpy as np
import streamlit as st
from pyvis.network import Network
from sklearn.metrics.pairwise import cosine_similarity
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from html_utils import build_graph_node_attrs
from pipeline_utils import (
    PipelineExecutionError,
    classify_match_severity,
    compute_connected_clusters,
    extract_threshold_pairs,
    run_analysis_pipeline,
)
from text_utils import clean_text


APP_PATH = REPO_ROOT / "app.py"


def load_function_from_app(func_name, extra_globals=None):
    """Compile and return a top-level function defined in app.py."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == func_name
    )
    module_ast = ast.Module(body=[func_node], type_ignores=[])
    ast.fix_missing_locations(module_ast)
    namespace = {"re": re, "unicodedata": unicodedata}
    if extra_globals:
        namespace.update(extra_globals)
    exec(compile(module_ast, str(APP_PATH), "exec"), namespace)
    return namespace[func_name]


class TestThresholdBoundaryAndCrossViewConsistency(unittest.TestCase):
    """Verify inclusive >= rule across clustering, graph edges, and match pairs."""

    @classmethod
    def setUpClass(cls):
        cls.create_graph = staticmethod(
            load_function_from_app(
                "create_graph",
                extra_globals={
                    "nx": nx,
                    "Network": Network,
                    "json": json,
                    "build_graph_node_attrs": build_graph_node_attrs,
                },
            )
        )

    def _extract_graph_edges(self, records, sim_matrix, threshold):
        graph_html = self.create_graph(records, sim_matrix, threshold=threshold, height=520)
        edges_match = re.search(r"edges = new vis\.DataSet\((.*?)\);", graph_html)
        self.assertIsNotNone(edges_match)
        edges = json.loads(edges_match.group(1))
        return sorted((min(e["from"], e["to"]), max(e["from"], e["to"])) for e in edges)

    def test_equal_below_and_above_across_standard_thresholds(self):
        records = ["A", "B"]
        for threshold in (0.00, 0.75, 0.80, 0.90, 1.00):
            with self.subTest(threshold=threshold, case="equal"):
                sim = np.array([[1.0, threshold], [threshold, 1.0]])
                clusters = compute_connected_clusters(sim, threshold=threshold)
                pairs = extract_threshold_pairs(sim, threshold=threshold)
                graph_edges = self._extract_graph_edges(records, sim, threshold=threshold)

                self.assertEqual(clusters, [[0, 1]])
                self.assertEqual([(i, j) for i, j, _ in pairs], [(0, 1)])
                self.assertEqual(graph_edges, [(0, 1)])

            below = threshold - 1e-4
            with self.subTest(threshold=threshold, case="below"):
                sim = np.array([[1.0, below], [below, 1.0]])
                clusters = compute_connected_clusters(sim, threshold=threshold)
                pairs = extract_threshold_pairs(sim, threshold=threshold)
                graph_edges = self._extract_graph_edges(records, sim, threshold=threshold)

                self.assertEqual(clusters, [])
                self.assertEqual(pairs, [])
                self.assertEqual(graph_edges, [])

            if threshold < 1.0:
                above = threshold + 1e-4
                with self.subTest(threshold=threshold, case="above"):
                    sim = np.array([[1.0, above], [above, 1.0]])
                    clusters = compute_connected_clusters(sim, threshold=threshold)
                    pairs = extract_threshold_pairs(sim, threshold=threshold)
                    graph_edges = self._extract_graph_edges(records, sim, threshold=threshold)

                    self.assertEqual(clusters, [[0, 1]])
                    self.assertEqual([(i, j) for i, j, _ in pairs], [(0, 1)])
                    self.assertEqual(graph_edges, [(0, 1)])

    def test_zero_threshold_excludes_negative_and_includes_orthogonal_zero(self):
        records = ["Orthogonal A", "Orthogonal B", "Opposite"]
        sim = np.array(
            [
                [1.0, 0.0, -0.25],
                [0.0, 1.0, -0.10],
                [-0.25, -0.10, 1.0],
            ]
        )
        self.assertEqual(compute_connected_clusters(sim, threshold=0.00), [[0, 1]])
        self.assertEqual(
            [(i, j) for i, j, _ in extract_threshold_pairs(sim, threshold=0.00)],
            [(0, 1)],
        )
        self.assertEqual(self._extract_graph_edges(records, sim, threshold=0.00), [(0, 1)])

    def test_tab1_and_tab2_parity_with_exact_boundary_edges(self):
        records = ["R0", "R1", "R2", "R3", "R4"]
        sim = np.array(
            [
                [1.00, 0.75, 0.20, 0.10, 0.10],
                [0.75, 1.00, 0.80, 0.10, 0.10],
                [0.20, 0.80, 1.00, 0.10, 0.10],
                [0.10, 0.10, 0.10, 1.00, 1.00],
                [0.10, 0.10, 0.10, 1.00, 1.00],
            ]
        )

        expected_by_threshold = {
            0.75: ([[0, 1, 2], [3, 4]], [(0, 1), (1, 2), (3, 4)]),
            0.80: ([[1, 2], [3, 4]], [(1, 2), (3, 4)]),
            0.90: ([[3, 4]], [(3, 4)]),
            1.00: ([[3, 4]], [(3, 4)]),
        }
        for threshold, (expected_clusters, expected_edges) in expected_by_threshold.items():
            with self.subTest(threshold=threshold):
                clusters = compute_connected_clusters(sim, threshold=threshold)
                pairs = extract_threshold_pairs(sim, threshold=threshold)
                graph_edges = self._extract_graph_edges(records, sim, threshold=threshold)

                self.assertEqual(clusters, expected_clusters)
                self.assertEqual([(i, j) for i, j, _ in pairs], expected_edges)
                self.assertEqual(graph_edges, expected_edges)

                g = nx.Graph()
                g.add_nodes_from(range(len(records)))
                g.add_edges_from(graph_edges)
                graph_clusters = sorted(
                    [sorted(c) for c in nx.connected_components(g) if len(c) > 1],
                    key=lambda c: c[0],
                )
                self.assertEqual(clusters, graph_clusters)


class TestExactDuplicatePrecisionNormalization(unittest.TestCase):
    """Verify float32/float64 self-similarity precision at threshold 1.00."""

    @classmethod
    def setUpClass(cls):
        cls.clean_text = staticmethod(clean_text)

    def test_identical_cleaned_records_with_float32_and_float64_match_at_1_00(self):
        rng = np.random.default_rng(0)
        base_vecs = rng.normal(size=(50, 384)).astype(np.float32)

        for dtype_name, vecs in (
            ("float32", base_vecs),
            ("float64", base_vecs.astype(np.float64)),
        ):
            with self.subTest(dtype=dtype_name):
                # Pair identical vectors at indices i and i + 50
                paired_vecs = np.vstack([vecs, vecs])
                records = [f"Record {i}" for i in range(50)] + [f"Record {i}" for i in range(50)]

                result = run_analysis_pipeline(
                    records=records,
                    translate_fn=lambda x: x,
                    clean_fn=self.clean_text,
                    encode_fn=lambda texts, v=paired_vecs: v,
                    similarity_fn=cosine_similarity,
                    keyword_fn=lambda t: ["record"],
                )

                sim = result["similarity_matrix"]
                clusters = compute_connected_clusters(sim, threshold=1.00)
                pairs = extract_threshold_pairs(sim, threshold=1.00)

                expected = [[i, i + 50] for i in range(50)]
                self.assertEqual(clusters, expected)
                self.assertEqual([(i, j) for i, j, _ in pairs], [(i, i + 50) for i in range(50)])
                for i in range(50):
                    self.assertEqual(float(sim[i, i + 50]), 1.0)
                    self.assertEqual(float(sim[i + 50, i]), 1.0)

    def test_different_cleaned_records_with_high_similarity_not_promoted_to_1_0(self):
        records = ["First distinct record", "Second distinct record"]
        high_but_not_one = np.array(
            [
                [1.0, 0.9999995],
                [0.9999995, 1.0],
            ],
            dtype=float,
        )
        result = run_analysis_pipeline(
            records=records,
            translate_fn=lambda x: x,
            clean_fn=self.clean_text,
            encode_fn=lambda texts: np.array([[1.0, 0.0], [1.0, 1e-3]], dtype=float),
            similarity_fn=lambda emb: high_but_not_one,
            keyword_fn=lambda t: [t.split()[0]],
        )

        sim = result["similarity_matrix"]
        self.assertLess(float(sim[0, 1]), 1.0)
        self.assertEqual(compute_connected_clusters(sim, threshold=1.00), [])
        self.assertEqual(extract_threshold_pairs(sim, threshold=1.00), [])

    def test_identical_cleaned_records_far_below_1_0_not_forced_to_1_0(self):
        records = ["Same text", "Same text"]
        low_mock_sim = np.array([[1.0, 0.5], [0.5, 1.0]], dtype=float)
        result = run_analysis_pipeline(
            records=records,
            translate_fn=lambda x: x,
            clean_fn=self.clean_text,
            encode_fn=lambda texts: np.array([[1.0, 0.0], [0.5, 0.866]], dtype=float),
            similarity_fn=lambda emb: low_mock_sim,
            keyword_fn=lambda t: ["same"],
        )
        self.assertAlmostEqual(float(result["similarity_matrix"][0, 1]), 0.5)


class TestSeverityClassification(unittest.TestCase):
    """Verify fixed absolute severity categories independent of threshold."""

    def test_severity_bands_and_exact_duplicate_flag(self):
        self.assertEqual(classify_match_severity(0.00), ("badge-low", "LOW"))
        self.assertEqual(classify_match_severity(0.75), ("badge-low", "LOW"))
        self.assertEqual(classify_match_severity(0.7999), ("badge-low", "LOW"))

        self.assertEqual(classify_match_severity(0.80), ("badge-medium", "MODERATE"))
        self.assertEqual(classify_match_severity(0.85), ("badge-medium", "MODERATE"))
        self.assertEqual(classify_match_severity(0.8999), ("badge-medium", "MODERATE"))

        self.assertEqual(classify_match_severity(0.90), ("badge-high", "CRITICAL"))
        self.assertEqual(classify_match_severity(0.95), ("badge-high", "CRITICAL"))
        self.assertEqual(classify_match_severity(1.00), ("badge-high", "CRITICAL"))

        self.assertEqual(
            classify_match_severity(1.00, is_exact_duplicate=True),
            ("badge-high", "EXACT DUPLICATE"),
        )

    def test_invalid_severity_scores_rejected(self):
        for bad_score in (True, False, None, "0.9", float("nan"), float("inf")):
            with self.assertRaises(PipelineExecutionError):
                classify_match_severity(bad_score)


class TestAppThresholdSliderAndUiConsistency(unittest.TestCase):
    """AppTest verifying slider bounds, inclusive matching, labels, and severity separation."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_slider_boundaries_labels_and_threshold_reruns(self):
        # Embeddings in 3D producing exact cosine boundary pairs against anchor 0:
        # 0 & 1: identical cleaned & original -> 1.00 (EXACT DUPLICATE)
        # 0 & 2: formatting variant ("Alpha item" vs "alpha item!") -> 1.00 (CRITICAL, NOT EXACT DUPLICATE)
        # 0 & 3: cos = 0.90 -> 0.90 (CRITICAL)
        # 0 & 4: cos = 0.80 -> 0.80 (MODERATE)
        # 0 & 5: cos = 0.75 -> 0.75 (LOW)
        # 0 & 6: cos = 0.00 -> 0.00 (LOW)
        # Note: pairs among 3,4,5 also have high mutual cosines since all lie in positive quadrant;
        # we verify exact match counts and labels directly from expected pairs.
        v0 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v3 = np.array([0.90, np.sqrt(1.0 - 0.90**2), 0.0], dtype=np.float32)
        v4 = np.array([0.80, np.sqrt(1.0 - 0.80**2), 0.0], dtype=np.float32)
        v5 = np.array([0.75, np.sqrt(1.0 - 0.75**2), 0.0], dtype=np.float32)
        v6 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        embeddings = np.vstack([v0, v0, v0, v3, v4, v5, v6])

        class FakeModel:
            def encode(self, texts):
                return embeddings

        records_text = "\n".join(
            [
                "Alpha item",
                "Alpha item",
                "alpha item!",
                "Ninety percent item",
                "Eighty percent item",
                "Seventy five item",
                "Orthogonal topic",
            ]
        )

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            at = AppTest.from_file(str(APP_PATH), default_timeout=30)
            at.run()

            next(b for b in at.sidebar.button if b.label == "Advanced Settings").click()
            at.run()
            slider = at.slider[0]
            self.assertEqual(slider.min, 0.0)
            self.assertEqual(slider.max, 1.0)
            self.assertEqual(slider.value, 0.75)
            self.assertEqual(slider.step, 0.05)

            next(b for b in at.sidebar.button if b.label == "Find Duplicates").click()
            at.run()
            at.text_area[0].set_value(records_text)
            at.button[0].click()
            at.run()
            self.assertEqual(list(at.exception), [])

            # Check UI copy aligns with >= at default 0.75
            md_075 = "\n".join(m.value for m in at.markdown)
            self.assertIn("In 1 duplicate group(s) (&ge; 0.75)", md_075)
            self.assertIn("at or above your matching threshold (0.75)", md_075)
            self.assertIn("Semantic Link (Score &ge; Threshold)", md_075)
            self.assertIn("CONFIRMED DUPLICATE (1.00)", md_075)
            self.assertIn("Exact Match", md_075)
            # Confirmed high-similarity formatting variant ("Alpha item" vs "alpha item!") must use
            # separate similarity strength instead of a misleading CRITICAL conflict badge.
            self.assertIn("Strength: High", md_075)
            self.assertNotIn("CRITICAL (", md_075)
            # Confirmed match in [0.75, 0.85) must not falsely claim "borderline similarity"
            self.assertNotIn("Recommended (borderline similarity)", md_075)

            # Verify expected KPI match count at each boundary threshold against extract_threshold_pairs
            sim = at.session_state["similarity_matrix"]
            for threshold_val in (0.75, 0.80, 0.90, 1.00, 0.00):
                with self.subTest(threshold=threshold_val):
                    next(b for b in at.sidebar.button if b.label == "Advanced Settings").click()
                    at.run()
                    at.slider[0].set_value(threshold_val)
                    at.run()
                    next(b for b in at.sidebar.button if b.label == "Analysis Results").click()
                    at.run()
                    self.assertEqual(list(at.exception), [])
                    md = "\n".join(m.value for m in at.markdown)

                    expected_pairs = extract_threshold_pairs(sim, threshold_val)
                    expected_clusters = compute_connected_clusters(sim, threshold_val)

                    self.assertIn(f"In {len(expected_clusters)} duplicate group(s) (&ge; {threshold_val:.2f})", md)
                    self.assertIn(f'<div class="kpi-value">{len(expected_pairs)}</div>', md)

                    if threshold_val == 1.00:
                        # Only (0,1), (0,2), (1,2) have score 1.00: 1 Exact Match and 2 Strength: High
                        self.assertEqual(len(expected_pairs), 3)
                        self.assertEqual(expected_clusters, [[0, 1, 2]])
                        self.assertEqual(md.count("CONFIRMED DUPLICATE (1.00)"), 3)
                        self.assertEqual(md.count('<span class="strength-pill">Exact Match</span>'), 1)
                        self.assertEqual(md.count('<span class="strength-pill">Strength: High</span>'), 2)
                        self.assertNotIn('<span class="strength-pill">Strength: Moderate</span>', md)
                        self.assertNotIn('<span class="strength-pill">Strength: Low</span>', md)
                    elif threshold_val == 0.00:
                        # Orthogonal pairs (score 0.00) must be included and tagged Strength: Low
                        self.assertIn("CONFIRMED DUPLICATE (0.00)", md)
                        self.assertIn("Strength: Low", md)


if __name__ == "__main__":
    unittest.main()
