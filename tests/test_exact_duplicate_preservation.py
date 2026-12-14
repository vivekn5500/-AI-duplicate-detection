"""Focused unit and integration tests for T-12F-C exact duplicate preservation."""

import ast
import json
import os
import re
import sys
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import fitz
import networkx as nx
import numpy as np
import streamlit as st
from pyvis.network import Network
from sklearn.metrics.pairwise import cosine_similarity
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from html_utils import (
    build_cluster_card_html,
    build_graph_node_attrs,
    build_match_card_html,
    clean_html_for_markdown,
)
from pipeline_utils import compute_connected_clusters, run_analysis_pipeline
from text_utils import clean_text
from upload_utils import MAX_RECORDS, parse_csv_bytes, parse_pdf_bytes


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


def _deterministic_encode(texts):
    """Map distinct cleaned strings to deterministic unit vectors for unit tests."""
    vectors = []
    for text in texts:
        if "alpha" in text or "hello" in text:
            vectors.append([1.0, 0.0, 0.0])
        elif "near" in text:
            vectors.append([0.92, 0.39, 0.0])
        else:
            vectors.append([0.0, 0.0, 1.0])
    return np.asarray(vectors, dtype=float)


class TestExactDuplicatePipelinePreservation(unittest.TestCase):
    """Verify exact duplicates and original positions survive run_analysis_pipeline()."""

    @classmethod
    def setUpClass(cls):
        cls.clean_text = staticmethod(clean_text)

    def test_two_identical_records_preserved_and_clustered(self):
        records = ["Alpha record", "Alpha record"]
        result = run_analysis_pipeline(
            records=records,
            translate_fn=lambda x: x,
            clean_fn=self.clean_text,
            encode_fn=_deterministic_encode,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [t.split()[0]],
        )

        self.assertEqual(result["original_data"], records)
        self.assertEqual(result["cleaned_data"], ["alpha record", "alpha record"])
        self.assertEqual(result["record_indices"], [0, 1])
        self.assertEqual(result["similarity_matrix"].shape, (2, 2))
        self.assertAlmostEqual(float(result["similarity_matrix"][0, 1]), 1.0, places=6)
        self.assertEqual(
            compute_connected_clusters(result["similarity_matrix"], threshold=0.75),
            [[0, 1]],
        )

    def test_multiple_identical_records_preserved(self):
        records = ["Alpha record"] * 4
        keyword_fn = Mock(side_effect=lambda t: [t.split()[0]])
        result = run_analysis_pipeline(
            records=records,
            translate_fn=lambda x: x,
            clean_fn=self.clean_text,
            encode_fn=_deterministic_encode,
            similarity_fn=cosine_similarity,
            keyword_fn=keyword_fn,
        )

        self.assertEqual(len(result["original_data"]), 4)
        self.assertEqual(result["record_indices"], [0, 1, 2, 3])
        self.assertEqual(result["similarity_matrix"].shape, (4, 4))
        # YAKE cached per unique cleaned text
        keyword_fn.assert_called_once_with("alpha record")
        self.assertEqual(
            result["keywords"],
            {0: ["alpha"], 1: ["alpha"], 2: ["alpha"], 3: ["alpha"]},
        )
        self.assertEqual(
            compute_connected_clusters(result["similarity_matrix"], threshold=0.75),
            [[0, 1, 2, 3]],
        )

    def test_identical_records_mixed_with_semantic_near_match(self):
        records = [
            "Alpha record",
            "Beta orthogonal topic",
            "Alpha record",
            "Alpha near match",
        ]
        result = run_analysis_pipeline(
            records=records,
            translate_fn=lambda x: x,
            clean_fn=self.clean_text,
            encode_fn=_deterministic_encode,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [t.split()[0]],
        )

        self.assertEqual(result["original_data"], records)
        self.assertEqual(result["record_indices"], [0, 1, 2, 3])
        clusters = compute_connected_clusters(result["similarity_matrix"], threshold=0.75)
        self.assertEqual(clusters, [[0, 2, 3]])

    def test_whitespace_punctuation_and_casing_variations_preserved(self):
        records = [
            "Hello world!",
            "  hello   world  ",
            "HELLO, WORLD?",
        ]
        keyword_fn = Mock(return_value=["hello", "world"])
        result = run_analysis_pipeline(
            records=records,
            translate_fn=lambda x: x,
            clean_fn=self.clean_text,
            encode_fn=_deterministic_encode,
            similarity_fn=cosine_similarity,
            keyword_fn=keyword_fn,
        )

        self.assertEqual(result["original_data"], records)
        self.assertEqual(result["cleaned_data"], ["hello world", "hello world", "hello world"])
        self.assertEqual(result["record_indices"], [0, 1, 2])
        keyword_fn.assert_called_once_with("hello world")
        self.assertEqual(
            compute_connected_clusters(result["similarity_matrix"], threshold=0.75),
            [[0, 1, 2]],
        )

    def test_punctuation_only_preceding_duplicates_preserves_original_indices(self):
        records = ["--- !!!", "Alpha record", "???", "Alpha record"]
        result = run_analysis_pipeline(
            records=records,
            translate_fn=lambda x: x,
            clean_fn=self.clean_text,
            encode_fn=_deterministic_encode,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [t.split()[0]],
        )

        self.assertEqual(result["original_data"], ["Alpha record", "Alpha record"])
        self.assertEqual(result["cleaned_data"], ["alpha record", "alpha record"])
        self.assertEqual(result["record_indices"], [1, 3])
        self.assertEqual(
            compute_connected_clusters(result["similarity_matrix"], threshold=0.75),
            [[0, 1]],
        )

        empty_result = run_analysis_pipeline(
            records=["---", "???"],
            translate_fn=lambda x: x,
            clean_fn=self.clean_text,
            encode_fn=_deterministic_encode,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [],
        )
        self.assertEqual(empty_result["cleaned_data"], [])
        self.assertEqual(empty_result["record_indices"], [])

    def test_csv_duplicate_rows_and_pdf_duplicate_lines_preserved(self):
        csv_bytes = "text\nAlpha record\nBeta topic\nAlpha record\n".encode("utf-8")
        csv_records = parse_csv_bytes(csv_bytes)
        csv_res = run_analysis_pipeline(
            records=csv_records,
            translate_fn=lambda x: x,
            clean_fn=self.clean_text,
            encode_fn=_deterministic_encode,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [t.split()[0]],
        )
        self.assertEqual(csv_res["original_data"], ["Alpha record", "Beta topic", "Alpha record"])
        self.assertEqual(csv_res["record_indices"], [0, 1, 2])
        self.assertEqual(
            compute_connected_clusters(csv_res["similarity_matrix"], threshold=0.75),
            [[0, 2]],
        )

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Alpha record\nBeta topic\nAlpha record")
        pdf_records = parse_pdf_bytes(doc.tobytes())
        pdf_res = run_analysis_pipeline(
            records=pdf_records,
            translate_fn=lambda x: x,
            clean_fn=self.clean_text,
            encode_fn=_deterministic_encode,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [t.split()[0]],
        )
        self.assertEqual(pdf_res["original_data"], ["Alpha record", "Beta topic", "Alpha record"])
        self.assertEqual(pdf_res["record_indices"], [0, 1, 2])
        self.assertEqual(
            compute_connected_clusters(pdf_res["similarity_matrix"], threshold=0.75),
            [[0, 2]],
        )

    def test_pipeline_scale_with_many_duplicates_and_yake_cache(self):
        records = ["Alpha record" if i % 2 == 0 else "Beta topic" for i in range(MAX_RECORDS)]
        keyword_fn = Mock(side_effect=lambda t: [t.split()[0]])
        result = run_analysis_pipeline(
            records=records,
            translate_fn=lambda x: x,
            clean_fn=self.clean_text,
            encode_fn=_deterministic_encode,
            similarity_fn=cosine_similarity,
            keyword_fn=keyword_fn,
        )

        self.assertEqual(len(result["original_data"]), MAX_RECORDS)
        self.assertEqual(result["record_indices"], list(range(MAX_RECORDS)))
        self.assertEqual(result["similarity_matrix"].shape, (MAX_RECORDS, MAX_RECORDS))
        self.assertEqual(keyword_fn.call_count, 2)


class TestDuplicateCardHtmlAndGraphParity(unittest.TestCase):
    """Verify html_utils position badges, escaping, and create_graph duplicate nodes."""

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

    def test_cluster_card_position_labels_and_escaping(self):
        rendered = clean_html_for_markdown(
            build_cluster_card_html(
                group_number=1,
                items=["Same text", "<script>alert(1)</script>"],
                keywords=["same"],
                item_positions=[2, "<img src=x onerror=alert(1)>"],
            )
        )
        self.assertIn("• Same text", rendered)
        self.assertIn("(Record #2)", rendered)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)
        self.assertIn("(Record #&lt;img src=x onerror=alert(1)&gt;)", rendered)
        self.assertNotIn("<script>", rendered)
        self.assertNotIn("<img ", rendered)

        # Omitting item_positions preserves legacy output without position badges
        legacy = clean_html_for_markdown(
            build_cluster_card_html(group_number=1, items=["Same text"], keywords=["same"])
        )
        self.assertNotIn("(Record #", legacy)

    def test_match_card_position_labels_exact_label_and_escaping(self):
        rendered = clean_html_for_markdown(
            build_match_card_html(
                match_number=1,
                badge_style="badge-high",
                level_text="EXACT DUPLICATE",
                score=1.0,
                record_a="<b>Dup</b>",
                record_b="<b>Dup</b>",
                common_terms="dup",
                pos_a=1,
                pos_b="<script>3</script>",
            )
        )
        self.assertIn("EXACT DUPLICATE (1.00)", rendered)
        self.assertIn("(Record #1)", rendered)
        self.assertIn("(Record #&lt;script&gt;3&lt;/script&gt;)", rendered)
        self.assertIn("&lt;b&gt;Dup&lt;/b&gt;", rendered)
        self.assertNotIn("<script>", rendered)

        legacy = clean_html_for_markdown(
            build_match_card_html(
                match_number=1,
                badge_style="badge-high",
                level_text="CRITICAL",
                score=0.95,
                record_a="Alpha",
                record_b="Beta",
                common_terms="shared",
            )
        )
        self.assertIn(">A:</strong> Alpha", legacy)
        self.assertNotIn("(Record #", legacy)

    def test_create_graph_renders_separate_connected_nodes_for_duplicates(self):
        records = ["Dup text", "Other text", "Dup text"]
        sim_matrix = [
            [1.0, 0.1, 1.0],
            [0.1, 1.0, 0.1],
            [1.0, 0.1, 1.0],
        ]
        graph_html = self.create_graph(records, sim_matrix, threshold=0.75, height=520)

        nodes_match = re.search(r"nodes = new vis\.DataSet\((.*?)\);", graph_html)
        edges_match = re.search(r"edges = new vis\.DataSet\((.*?)\);", graph_html)
        self.assertIsNotNone(nodes_match)
        self.assertIsNotNone(edges_match)

        nodes = json.loads(nodes_match.group(1))
        edges = json.loads(edges_match.group(1))

        self.assertEqual(sorted(node["id"] for node in nodes), [0, 1, 2])
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0]["from"], 0)
        self.assertEqual(edges[0]["to"], 2)


class TestAppExactDuplicateIntegration(unittest.TestCase):
    """AppTest verifying exact duplicate preservation, UI labels, and state clearing."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_app_preserves_duplicates_shows_positions_and_clears_state(self):
        fake_model = Mock()
        fake_model.encode.side_effect = [
            np.array(
                [
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [1.0, 0.0],
                ],
                dtype=float,
            ),
            RuntimeError("Simulated encode failure"),
        ]

        with patch("model_utils.SentenceTransformer", return_value=fake_model):
            at = AppTest.from_file(str(APP_PATH), default_timeout=30)
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value(
                "---\nAlpha item\nBeta unrelated\nAlpha item"
            )
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertEqual(
                at.session_state["original_data"],
                ["Alpha item", "Beta unrelated", "Alpha item"],
            )
            self.assertEqual(at.session_state["record_indices"], [1, 2, 3])

            md_all = "\n".join(m.value for m in at.markdown)
            # KPI metrics reflect all 3 surviving records, 1 exact match, 1 cluster
            self.assertIn('<div class="kpi-value">3</div>', md_all)
            self.assertIn('<div class="kpi-value">1</div>', md_all)
            # Tab 1 cluster card shows both identical items with 1-based input positions
            self.assertIn("Group 1", md_all)
            self.assertIn("(2 matching items)", md_all)
            self.assertIn("• Alpha item", md_all)
            self.assertIn("(Record #2)", md_all)
            self.assertIn("(Record #4)", md_all)
            # Tab 1/3 match card identifies confirmed duplicate + exact match strength cleanly
            self.assertIn("CONFIRMED DUPLICATE (1.00)", md_all)
            self.assertIn("Exact Match", md_all)
            # Tab 4 heatmap uses original 1-based positions
            df = at.dataframe[0].value
            self.assertEqual(
                list(df.index),
                [
                    "Item 2 (Alpha item)",
                    "Item 3 (Beta unrelated)",
                    "Item 4 (Alpha item)",
                ],
            )

            # Empty input clears record_indices
            next(b for b in at.button if b.label == "DupDetector AI").click()
            at.run()
            at.text_area[0].set_value("")
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()
            self.assertIsNone(at.session_state["record_indices"])
            self.assertIsNone(at.session_state["original_data"])

            # Re-populate, then verify failed run also clears record_indices
            fake_model.encode.side_effect = [
                np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float),
                RuntimeError("Simulated failure"),
            ]
            at.text_area[0].set_value("Alpha item\nAlpha item")
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()
            self.assertEqual(at.session_state["record_indices"], [0, 1])

            next(b for b in at.button if b.label == "DupDetector AI").click()
            at.run()
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()
            self.assertIsNone(at.session_state["record_indices"])
            self.assertIsNone(at.session_state["similarity_matrix"])


if __name__ == "__main__":
    unittest.main()
