"""Focused unit tests for T-10B in-memory PyVis graph generation."""

import ast
import json
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import networkx as nx
from pyvis.network import Network

from html_utils import build_graph_node_attrs


APP_PATH = REPO_ROOT / "app.py"
GRAPH_FILE_PATH = REPO_ROOT / "graph.html"


def load_create_graph_from_app():
    """Compile and return the exact create_graph function defined in app.py."""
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


class TestInMemoryGraphGeneration(unittest.TestCase):
    """Verify create_graph() builds HTML in memory without touching graph.html."""

    @classmethod
    def setUpClass(cls):
        cls.create_graph = staticmethod(load_create_graph_from_app())

    def test_create_graph_returns_valid_html_with_inline_assets(self):
        data = [
            "The weather is very sunny and warm today.",
            "It is extremely bright, sunny, and warm outside.",
            "Designing databases requires normal form scaling.",
        ]
        sim_matrix = [
            [1.0, 0.88, 0.12],
            [0.88, 1.0, 0.10],
            [0.12, 0.10, 1.0],
        ]

        graph_html = self.create_graph(data, sim_matrix, threshold=0.75, height=700)

        self.assertIsInstance(graph_html, str)
        self.assertIn("<html>", graph_html)
        self.assertIn("</head>", graph_html)
        self.assertIn("</html>", graph_html)
        self.assertIn("vis.Network", graph_html)
        # Inlined PyVis assets (cdn_resources="in_line") instead of relative lib/ script URL
        self.assertIn("vis-tooltip", graph_html)
        self.assertIn("neighbourhoodHighlight", graph_html)
        self.assertNotIn('<script src="lib/bindings/utils.js">', graph_html)
        self.assertIn("height: 700px", graph_html)
        # Light enterprise canvas styling matching dashboard background
        self.assertIn("#F7F8FA", graph_html)
        self.assertNotIn("#070A10", graph_html)

    def test_create_graph_preserves_labels_escaped_tooltips_and_edges(self):
        data = [
            "A & B < C > D",
            '<a href="javascript:alert(1)"><img src=x onerror=alert(1)></a>',
            "Unmatched node text",
        ]
        sim_matrix = [
            [1.0, 0.91, 0.10],
            [0.91, 1.0, 0.20],
            [0.10, 0.20, 1.0],
        ]

        graph_html = self.create_graph(data, sim_matrix, threshold=0.75, height=520)

        nodes_match = re.search(r"nodes = new vis\.DataSet\((.*?)\);", graph_html)
        edges_match = re.search(r"edges = new vis\.DataSet\((.*?)\);", graph_html)
        self.assertIsNotNone(nodes_match)
        self.assertIsNotNone(edges_match)

        nodes = json.loads(nodes_match.group(1))
        edges = json.loads(edges_match.group(1))

        labels_by_id = {node["id"]: node["label"] for node in nodes}
        titles_by_id = {node["id"]: node["title"] for node in nodes}

        self.assertEqual(labels_by_id[0], "A & B < C > D")
        self.assertEqual(titles_by_id[0], "A &amp; B &lt; C &gt; D")
        self.assertIn("&lt;a href=&quot;javascript:alert(1)&quot;&gt;", titles_by_id[1])
        self.assertNotIn("<img ", titles_by_id[1])

        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0]["from"], 0)
        self.assertEqual(edges[0]["to"], 1)
        self.assertEqual(edges[0]["title"], "Cosine Similarity: 0.91")

    def test_create_graph_does_not_modify_existing_graph_html_file(self):
        before_stat = GRAPH_FILE_PATH.stat()
        before_bytes = GRAPH_FILE_PATH.read_bytes()

        self.create_graph(
            ["Record one", "Record two"],
            [[1.0, 0.9], [0.9, 1.0]],
            threshold=0.75,
        )

        after_stat = GRAPH_FILE_PATH.stat()
        after_bytes = GRAPH_FILE_PATH.read_bytes()

        self.assertEqual(before_stat.st_mtime_ns, after_stat.st_mtime_ns)
        self.assertEqual(before_bytes, after_bytes)

    def test_app_py_tab2_uses_in_memory_graph_html_without_file_io(self):
        source = APP_PATH.read_text(encoding="utf-8")
        self.assertNotIn("save_graph(", source)
        self.assertNotIn("graph_file", source)
        self.assertNotIn('"graph.html"', source)
        self.assertNotIn("'graph.html'", source)
        self.assertIn('cdn_resources="in_line"', source)
        self.assertIn("return net.generate_html()", source)
        self.assertIn(
            "graph_html = create_graph(original_data, similarity_matrix, threshold, height=graph_height)",
            source,
        )
        self.assertIn(
            'st.iframe(graph_html, width="stretch", height=graph_height + 10)',
            source,
        )
        self.assertNotIn("components.html(", source)


if __name__ == "__main__":
    unittest.main()
