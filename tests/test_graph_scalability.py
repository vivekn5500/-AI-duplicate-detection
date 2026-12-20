"""Focused tests for T-14 graph scalability, deterministic subset selection, and safety."""

import ast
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
from sklearn.metrics.pairwise import cosine_similarity
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from graph_utils import MAX_GRAPH_EDGES, MAX_GRAPH_NODES, select_graph_subgraph
from html_utils import build_graph_node_attrs
from pipeline_utils import (
    compute_connected_clusters,
    extract_threshold_pairs,
    run_analysis_pipeline,
)
from text_utils import clean_text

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


def _parse_vis_dataset(graph_html):
    nodes_match = re.search(r"nodes = new vis\.DataSet\((.*?)\);", graph_html)
    edges_match = re.search(r"edges = new vis\.DataSet\((.*?)\);", graph_html)
    if nodes_match is None or edges_match is None:
        raise AssertionError("Expected vis.DataSet nodes and edges in generated graph HTML.")
    return json.loads(nodes_match.group(1)), json.loads(edges_match.group(1))


def _make_clustered_similarity(n, clusters, base_low=0.10):
    """Build deterministic (n, n) symmetric matrix with specified (indices, score) clusters."""
    sim = np.full((n, n), base_low, dtype=float)
    np.fill_diagonal(sim, 1.0)
    for indices, score in clusters:
        for pos_a in range(len(indices)):
            i = indices[pos_a]
            for pos_b in range(pos_a + 1, len(indices)):
                j = indices[pos_b]
                sim[i, j] = score
                sim[j, i] = score
    return sim


class TestGraphSubgraphSelection(unittest.TestCase):
    """Verify deterministic node/edge caps, prioritization, and edge-case handling."""

    def test_empty_and_disconnected_graphs(self):
        empty_sel = select_graph_subgraph([], [], threshold=0.75)
        self.assertEqual(empty_sel.selected_nodes, ())
        self.assertEqual(empty_sel.selected_edges, ())
        self.assertEqual(empty_sel.total_nodes, 0)
        self.assertEqual(empty_sel.total_edges, 0)
        self.assertFalse(empty_sel.is_truncated)

        # Small disconnected graph: all nodes kept, zero edges, not truncated
        small_n = 25
        small_sim = _make_clustered_similarity(small_n, clusters=[], base_low=0.15)
        small_sel = select_graph_subgraph([f"Item {i}" for i in range(small_n)], small_sim, 0.75)
        self.assertEqual(len(small_sel.selected_nodes), small_n)
        self.assertEqual(small_sel.selected_edges, ())
        self.assertFalse(small_sel.is_truncated)

        # Large disconnected graph (500 nodes, 0 edges): deterministic node cap
        large_n = 500
        large_sim = _make_clustered_similarity(large_n, clusters=[], base_low=0.20)
        large_sel = select_graph_subgraph([f"Item {i}" for i in range(large_n)], large_sim, 0.75)
        self.assertEqual(large_sel.total_nodes, 500)
        self.assertEqual(large_sel.total_edges, 0)
        self.assertEqual(large_sel.shown_nodes, MAX_GRAPH_NODES)
        self.assertEqual(large_sel.shown_edges, 0)
        self.assertTrue(large_sel.nodes_truncated)
        self.assertFalse(large_sel.edges_truncated)
        self.assertTrue(large_sel.is_truncated)
        self.assertEqual(large_sel.selected_nodes, tuple(range(MAX_GRAPH_NODES)))

    def test_prioritizes_meaningful_clusters_and_stronger_relationships(self):
        # 500 records where high-index records form meaningful clusters while 0..449 are singletons
        n = 500
        cluster_strong = ([480, 481, 482, 483, 484, 485], 0.96)  # size 6, score 0.96
        cluster_pair = ([460, 461], 0.99)  # size 2, score 0.99
        sim = _make_clustered_similarity(n, clusters=[cluster_strong, cluster_pair], base_low=0.10)
        records = [f"Record {i}" for i in range(n)]

        selection = select_graph_subgraph(records, sim, threshold=0.75)
        self.assertTrue(selection.is_truncated)
        self.assertEqual(selection.shown_nodes, MAX_GRAPH_NODES)
        selected_set = set(selection.selected_nodes)
        for node_id in cluster_strong[0] + cluster_pair[0]:
            self.assertIn(node_id, selected_set)

        # When clusters alone exceed max_nodes, stronger/larger clusters win deterministically
        sim_dense_clusters = _make_clustered_similarity(
            30,
            clusters=[
                ([0, 1, 2], 0.78),
                ([10, 11, 12, 13, 14], 0.95),
                ([20, 21, 22, 23, 24], 0.82),
            ],
            base_low=0.05,
        )
        capped = select_graph_subgraph(
            [f"R{i}" for i in range(30)],
            sim_dense_clusters,
            threshold=0.75,
            max_nodes=10,
            max_edges=25,
        )
        self.assertEqual(capped.selected_nodes, (10, 11, 12, 13, 14, 20, 21, 22, 23, 24))
        self.assertEqual(capped.shown_edges, 20)

    def test_edge_cap_preserves_cluster_connectivity_and_strongest_edges(self):
        # 100 nodes in a dense clique => 4,950 qualifying edges, exceeding MAX_GRAPH_EDGES
        n = 100
        rng = np.random.default_rng(7)
        noise = rng.uniform(0.76, 0.98, size=(n, n))
        sim = 0.5 * (noise + noise.T)
        np.fill_diagonal(sim, 1.0)
        # Ensure one standout edge (5, 95) has top score 0.995
        sim[5, 95] = 0.995
        sim[95, 5] = 0.995

        selection = select_graph_subgraph([f"Item {i}" for i in range(n)], sim, threshold=0.75)
        self.assertEqual(selection.total_nodes, 100)
        self.assertEqual(selection.total_edges, 4950)
        self.assertEqual(selection.shown_nodes, 100)
        self.assertEqual(selection.shown_edges, MAX_GRAPH_EDGES)
        self.assertFalse(selection.nodes_truncated)
        self.assertTrue(selection.edges_truncated)
        self.assertTrue(selection.is_truncated)

        # Maximum spanning forest keeps all 100 nodes connected in a single component
        g = nx.Graph()
        g.add_nodes_from(selection.selected_nodes)
        for u, v, _ in selection.selected_edges:
            g.add_edge(u, v)
        self.assertTrue(nx.is_connected(g))
        self.assertIn((5, 95, 0.995), selection.selected_edges)

    def test_selection_is_deterministic_for_identical_input(self):
        n = 500
        clusters = [([i * 5 + k for k in range(5)], 0.80 + 0.001 * i) for i in range(60)]
        sim = _make_clustered_similarity(n, clusters=clusters, base_low=0.10)
        records = [f"Rec {i}" for i in range(n)]

        first = select_graph_subgraph(records, sim, threshold=0.75)
        second = select_graph_subgraph(records, sim, threshold=0.75)
        self.assertEqual(first, second)


class TestCreateGraphScalabilityAndSecurity(unittest.TestCase):
    """Verify create_graph() scales to 100/500/1000 records and keeps XSS escaping."""

    @classmethod
    def setUpClass(cls):
        cls.create_graph = staticmethod(load_create_graph_from_app())

    def test_create_graph_handles_empty_and_disconnected_inputs(self):
        empty_html = self.create_graph([], [], threshold=0.75)
        nodes, edges = _parse_vis_dataset(empty_html)
        self.assertEqual(nodes, [])
        self.assertEqual(edges, [])

        dis_sim = _make_clustered_similarity(150, clusters=[], base_low=0.10)
        dis_html = self.create_graph([f"D{i}" for i in range(150)], dis_sim, threshold=0.75)
        dis_nodes, dis_edges = _parse_vis_dataset(dis_html)
        self.assertEqual(len(dis_nodes), MAX_GRAPH_NODES)
        self.assertEqual(dis_edges, [])

    def test_create_graph_scales_for_100_500_and_1000_records(self):
        for n in (100, 500, 1000):
            with self.subTest(record_count=n):
                clusters = [
                    ([i, i + 1, i + 2, i + 3], 0.92)
                    for i in range(0, n - 4, 10)
                ]
                # Add a high-similarity dense block in first 30 records to exceed edge cap at 1000
                if n >= 100:
                    clusters.append((list(range(0, 30)), 0.90))
                sim = _make_clustered_similarity(n, clusters=clusters, base_low=0.10)
                records = [f"Record {i}" for i in range(n)]

                html_first = self.create_graph(records, sim, threshold=0.75, height=520)
                html_second = self.create_graph(records, sim, threshold=0.75, height=520)

                nodes_1, edges_1 = _parse_vis_dataset(html_first)
                nodes_2, edges_2 = _parse_vis_dataset(html_second)

                self.assertEqual(nodes_1, nodes_2)
                self.assertEqual(edges_1, edges_2)
                self.assertLessEqual(len(nodes_1), MAX_GRAPH_NODES)
                self.assertLessEqual(len(edges_1), MAX_GRAPH_EDGES)
                self.assertGreater(len(nodes_1), 0)
                self.assertGreater(len(edges_1), 0)

    def test_xss_escaping_preserved_under_graph_limits(self):
        n = 500
        records = [f"Normal record {i}" for i in range(n)]
        records[490] = '<script>alert("xss")</script>'
        records[491] = '<img src=x onerror=alert(1)> & "test"'
        sim = _make_clustered_similarity(n, clusters=[([490, 491], 0.99)], base_low=0.05)

        graph_html = self.create_graph(records, sim, threshold=0.75, height=520)
        nodes, edges = _parse_vis_dataset(graph_html)
        self.assertEqual(len(nodes), MAX_GRAPH_NODES)
        self.assertEqual(len(edges), 1)

        by_id = {node["id"]: node for node in nodes}
        self.assertIn(490, by_id)
        self.assertIn(491, by_id)
        self.assertEqual(by_id[490]["title"], "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;")
        self.assertIn("&lt;img src=x onerror=alert(1)&gt; &amp; &quot;test&quot;", by_id[491]["title"])
        self.assertNotIn("<script>alert", by_id[490]["title"])
        self.assertNotIn("<img ", by_id[491]["title"])


class TestVisualizationLimitsPreserveAnalysisAndUiNotice(unittest.TestCase):
    """Verify graph caps do not alter KPIs/clusters/matches and UI displays notice."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_pipeline_clustering_and_kpis_unchanged_for_500_records(self):
        # 500 records across 100 clusters of 5 identical-cluster vectors
        n = 500
        records = [
            f"Cluster {chr(65 + (i // 5) % 26)}{chr(65 + (i // 130))} summary"
            for i in range(n)
        ]
        vecs = []
        for i in range(n):
            cid = i // 5
            angle = cid * 0.05
            # Distinct directions separated by > threshold or identical per cluster
            v = np.zeros(100, dtype=float)
            v[cid] = 1.0
            vecs.append(v)
        embeddings = np.asarray(vecs, dtype=float)

        result = run_analysis_pipeline(
            records=records,
            translate_fn=lambda x: x,
            clean_fn=clean_text,
            encode_fn=lambda texts: embeddings,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [t.split()[0]],
        )

        sim = result["hybrid_matrix"]
        clusters_before = compute_connected_clusters(sim, threshold=0.75)
        pairs_before = extract_threshold_pairs(sim, threshold=0.75)
        self.assertEqual(len(clusters_before), 100)
        self.assertEqual(len(pairs_before), 100 * 10)  # C(5,2)=10 per cluster

        sim_snapshot = sim.copy()
        selection = select_graph_subgraph(result["original_data"], sim, threshold=0.75)
        self.assertTrue(selection.is_truncated)
        self.assertEqual(selection.shown_nodes, MAX_GRAPH_NODES)
        self.assertEqual(selection.total_nodes, 500)
        self.assertEqual(selection.total_edges, 1000)

        # Underlying matrix, clusters, and threshold pairs are completely unchanged
        np.testing.assert_array_equal(sim, sim_snapshot)
        self.assertEqual(compute_connected_clusters(sim, threshold=0.75), clusters_before)
        self.assertEqual(extract_threshold_pairs(sim, threshold=0.75), pairs_before)

    def test_app_displays_subset_notice_and_preserves_full_kpis_for_500_records(self):
        n = 500
        records = [
            f"Topic {chr(65 + (i // 5) % 26)}{chr(65 + (i // 130))} summary"
            for i in range(n)
        ]
        vecs = np.zeros((n, 100), dtype=float)
        for i in range(n):
            vecs[i, i // 5] = 1.0

        fake_model = Mock()
        fake_model.encode.return_value = vecs

        with patch("model_utils.SentenceTransformer", return_value=fake_model):
            at = AppTest.from_file(str(APP_PATH), default_timeout=30)
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value("\n".join(records))
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            md_all = "\n".join(m.value for m in at.markdown)
            # Full KPI totals reflect all 500 records, 1000 duplicate pairs, 100 groups
            self.assertIn('<div class="kpi-value">500</div>', md_all)
            self.assertIn('<div class="kpi-value">1000</div>', md_all)
            self.assertIn("In 100 duplicate group(s)", md_all)

            info_texts = "\n".join(item.value for item in at.info)
            self.assertIn("showing 100 of 500 nodes", info_texts)
            self.assertIn("of 1000 qualifying edges", info_texts)
            self.assertIn("Visualization limits apply to this graph only", info_texts)


if __name__ == "__main__":
    unittest.main()
