"""Focused unit and integration tests for T-12F-B connected-component clustering."""

import ast
import itertools
import json
import os
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import networkx as nx
import numpy as np
import streamlit as st
from pyvis.network import Network
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from html_utils import build_graph_node_attrs
from pipeline_utils import PipelineExecutionError, compute_connected_clusters


APP_PATH = REPO_ROOT / "app.py"


def load_create_graph_from_app():
    """Compile and return the create_graph() function defined in app.py."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "create_graph"
    )
    module_ast = ast.Module(body=[func_node], type_ignores=[])
    ast.fix_missing_locations(module_ast)
    namespace = {
        "nx": nx,
        "Network": Network,
        "json": json,
        "build_graph_node_attrs": build_graph_node_attrs,
    }
    exec(compile(module_ast, str(APP_PATH), "exec"), namespace)
    return namespace["create_graph"]


class TestConnectedComponentClustering(unittest.TestCase):
    """Verify deterministic connected-component clustering using synthetic matrices."""

    def test_chain_ab_bc_with_weak_ac_forms_single_component(self):
        # Previously broken: 1 got marked visited with 0, leaving (1, 2) unclustered
        sim_matrix = np.array(
            [
                [1.0, 0.82, 0.45],
                [0.82, 1.0, 0.84],
                [0.45, 0.84, 1.0],
            ]
        )
        clusters = compute_connected_clusters(sim_matrix, threshold=0.75)
        self.assertEqual(clusters, [[0, 1, 2]])

    def test_hub_ac_bc_with_weak_ab_forms_single_component_without_overlap(self):
        # Previously broken: produced overlapping [[0, 2], [1, 2]]
        sim_matrix = np.array(
            [
                [1.0, 0.40, 0.82],
                [0.40, 1.0, 0.84],
                [0.82, 0.84, 1.0],
            ]
        )
        clusters = compute_connected_clusters(sim_matrix, threshold=0.75)
        self.assertEqual(clusters, [[0, 1, 2]])
        flattened = [idx for group in clusters for idx in group]
        self.assertEqual(len(flattened), len(set(flattened)))

    def test_three_disconnected_records_and_singleton_handling(self):
        sim_matrix = np.array(
            [
                [1.0, 0.20, 0.15],
                [0.20, 1.0, 0.30],
                [0.15, 0.30, 1.0],
            ]
        )
        self.assertEqual(compute_connected_clusters(sim_matrix, threshold=0.75), [])
        self.assertEqual(
            compute_connected_clusters(sim_matrix, threshold=0.75, include_singletons=True),
            [[0], [1], [2]],
        )

    def test_multiple_independent_components_and_singleton(self):
        # Components: {0, 3}, {1, 2, 5}, singleton {4}
        sim_matrix = np.array(
            [
                [1.00, 0.10, 0.10, 0.88, 0.10, 0.10],
                [0.10, 1.00, 0.80, 0.10, 0.10, 0.20],
                [0.10, 0.80, 1.00, 0.10, 0.10, 0.81],
                [0.88, 0.10, 0.10, 1.00, 0.10, 0.10],
                [0.10, 0.10, 0.10, 0.10, 1.00, 0.10],
                [0.10, 0.20, 0.81, 0.10, 0.10, 1.00],
            ]
        )
        clusters = compute_connected_clusters(sim_matrix, threshold=0.75)
        self.assertEqual(clusters, [[0, 3], [1, 2, 5]])

        all_components = compute_connected_clusters(
            sim_matrix, threshold=0.75, include_singletons=True
        )
        self.assertEqual(all_components, [[0, 3], [1, 2, 5], [4]])

    def test_input_order_independence_and_disjoint_membership(self):
        labels = ["R0", "R1", "R2", "R3", "R4"]
        # R0-R1-R2 form a transitive chain; R3-R4 form a second component
        base_matrix = np.array(
            [
                [1.00, 0.80, 0.30, 0.10, 0.10],
                [0.80, 1.00, 0.85, 0.10, 0.10],
                [0.30, 0.85, 1.00, 0.10, 0.10],
                [0.10, 0.10, 0.10, 1.00, 0.90],
                [0.10, 0.10, 0.10, 0.90, 1.00],
            ]
        )
        expected_label_sets = {frozenset(["R0", "R1", "R2"]), frozenset(["R3", "R4"])}

        for perm in itertools.permutations(range(len(labels))):
            perm_idx = list(perm)
            permuted_labels = [labels[i] for i in perm_idx]
            permuted_matrix = base_matrix[np.ix_(perm_idx, perm_idx)]

            clusters = compute_connected_clusters(permuted_matrix, threshold=0.75)
            flattened = [idx for group in clusters for idx in group]
            self.assertEqual(len(flattened), len(set(flattened)))

            for group in clusters:
                self.assertEqual(group, sorted(group))
            self.assertEqual(
                [group[0] for group in clusters],
                sorted(group[0] for group in clusters),
            )

            actual_label_sets = {
                frozenset(permuted_labels[idx] for idx in group) for group in clusters
            }
            self.assertEqual(actual_label_sets, expected_label_sets)

    def test_inclusive_greater_or_equal_threshold_boundary(self):
        sim_matrix = np.array(
            [
                [1.0, 0.75],
                [0.75, 1.0],
            ]
        )
        self.assertEqual(compute_connected_clusters(sim_matrix, threshold=0.75), [[0, 1]])
        self.assertEqual(compute_connected_clusters(sim_matrix, threshold=0.76), [])

    def test_empty_and_none_matrices_rejected(self):
        for bad_matrix in (None, [], [[]], np.empty((0, 0))):
            with self.subTest(matrix=bad_matrix):
                with self.assertRaises(PipelineExecutionError):
                    compute_connected_clusters(bad_matrix, threshold=0.75)

    def test_invalid_thresholds_rejected(self):
        sim_matrix = np.array([[1.0, 0.8], [0.8, 1.0]])
        bad_thresholds = (
            float("nan"),
            float("inf"),
            float("-inf"),
            -1.01,
            1.01,
            -5.0,
            2.0,
            None,
            "0.75",
            True,
            False,
            complex(0.5, 0.1),
        )
        for bad_threshold in bad_thresholds:
            with self.subTest(threshold=bad_threshold):
                with self.assertRaises(PipelineExecutionError):
                    compute_connected_clusters(sim_matrix, threshold=bad_threshold)

        # Valid boundary and numpy scalar thresholds continue to work
        self.assertEqual(compute_connected_clusters(sim_matrix, threshold=-1.0), [[0, 1]])
        self.assertEqual(compute_connected_clusters(sim_matrix, threshold=1.0), [])
        self.assertEqual(compute_connected_clusters(sim_matrix, threshold=np.float64(0.75)), [[0, 1]])

    def test_malformed_and_non_finite_matrices_rejected(self):
        bad_matrices = (
            [0.5, 0.8],  # 1D
            np.ones((2, 2, 2)),  # 3D
            [[1.0, 0.8], [0.8]],  # ragged
            [[1.0, 0.8, 0.2], [0.8, 1.0, 0.3]],  # non-square (2, 3)
            [[True, False], [False, True]],  # boolean
            [["1.0", "0.8"], ["0.8", "1.0"]],  # string
            [[1 + 0j, 0j], [0j, 1 + 0j]],  # complex
            [[1.0, float("nan")], [float("nan"), 1.0]],  # NaN
            [[1.0, float("inf")], [float("inf"), 1.0]],  # +Inf
            [[1.0, float("-inf")], [float("-inf"), 1.0]],  # -Inf
        )
        for bad_matrix in bad_matrices:
            with self.subTest(matrix=repr(bad_matrix)):
                with self.assertRaises(PipelineExecutionError):
                    compute_connected_clusters(bad_matrix, threshold=0.75)

    def test_invalid_record_count_and_dimension_mismatches_rejected(self):
        sim_matrix = np.array([[1.0, 0.8], [0.8, 1.0]])
        bad_counts = (True, False, 2.0, 2.5, "2", 0, -1, 1, 3)
        for bad_count in bad_counts:
            with self.subTest(record_count=bad_count):
                with self.assertRaises(PipelineExecutionError):
                    compute_connected_clusters(
                        sim_matrix,
                        threshold=0.75,
                        record_count=bad_count,
                    )


class TestTab1AndTab2GraphParity(unittest.TestCase):
    """Verify Tab 1 clustering agrees with connected components from create_graph()."""

    @classmethod
    def setUpClass(cls):
        cls.create_graph = staticmethod(load_create_graph_from_app())

    def test_clusters_match_graph_connected_components(self):
        records = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
        sim_matrix = [
            [1.00, 0.81, 0.30, 0.10, 0.10],
            [0.81, 1.00, 0.83, 0.10, 0.10],
            [0.30, 0.83, 1.00, 0.10, 0.10],
            [0.10, 0.10, 0.10, 1.00, 0.89],
            [0.10, 0.10, 0.10, 0.89, 1.00],
        ]
        threshold = 0.75

        graph_html = self.create_graph(records, sim_matrix, threshold=threshold, height=520)
        edges_match = re.search(r"edges = new vis\.DataSet\((.*?)\);", graph_html)
        self.assertIsNotNone(edges_match)
        edges = json.loads(edges_match.group(1))

        graph_from_tab2 = nx.Graph()
        graph_from_tab2.add_nodes_from(range(len(records)))
        for edge in edges:
            graph_from_tab2.add_edge(edge["from"], edge["to"])

        expected_tab2_components = sorted(
            [sorted(c) for c in nx.connected_components(graph_from_tab2) if len(c) > 1],
            key=lambda g: g[0],
        )
        tab1_clusters = compute_connected_clusters(sim_matrix, threshold=threshold)
        self.assertEqual(tab1_clusters, expected_tab2_components)


class TestAppTab1ClusteringIntegration(unittest.TestCase):
    """AppTest verifying Tab 1 renders unified connected components without overlap."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_tab1_renders_single_cluster_for_chain_and_preserves_records(self):
        # cos(0, 40 deg) ~= 0.766 > 0.75; cos(40, 80 deg) ~= 0.766 > 0.75;
        # cos(0, 80 deg) ~= 0.174 <= 0.75 -> connected chain [0, 1, 2]
        # Record 3 is orthogonal -> singleton (not in multi-record Cluster Cards)
        a0 = np.deg2rad(0.0)
        a1 = np.deg2rad(40.0)
        a2 = np.deg2rad(80.0)
        embeddings = np.array(
            [
                [np.cos(a0), np.sin(a0), 0.0],
                [np.cos(a1), np.sin(a1), 0.0],
                [np.cos(a2), np.sin(a2), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        fake_model = Mock()
        fake_model.encode.return_value = embeddings

        with patch("model_utils.SentenceTransformer", return_value=fake_model):
            at = AppTest.from_file(str(APP_PATH), default_timeout=30)
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value(
                "Record Alpha\nRecord Beta\nRecord Gamma\nRecord Delta"
            )
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertEqual(
                at.session_state["original_data"],
                ["Record Alpha", "Record Beta", "Record Gamma", "Record Delta"],
            )

            markdown_text = "\n".join(m.value for m in at.markdown)
            self.assertIn("Group 1", markdown_text)
            self.assertNotIn("Group 2", markdown_text)
            self.assertIn("(3 matching items)", markdown_text)
            self.assertIn("• Record Alpha", markdown_text)
            self.assertIn("• Record Beta", markdown_text)
            self.assertIn("• Record Gamma", markdown_text)
            self.assertNotIn("• Record Delta", markdown_text)


if __name__ == "__main__":
    unittest.main()
