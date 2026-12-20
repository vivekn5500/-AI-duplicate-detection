"""Focused unit tests for T-10A HTML injection and XSS protection."""

import ast
import json
import os
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "app.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import networkx as nx
from pyvis.network import Network

from html_utils import (
    build_cluster_card_html,
    build_graph_node_attrs,
    build_match_card_html,
    clean_html_for_markdown,
    escape_html,
)


class TestHtmlEscaping(unittest.TestCase):
    """Verify html.escape behavior across malicious, special, and normal text."""

    def test_script_tag_is_escaped(self):
        payload = "<script>alert(1)</script>"
        escaped = escape_html(payload)
        self.assertEqual(escaped, "&lt;script&gt;alert(1)&lt;/script&gt;")
        self.assertNotIn("<script>", escaped)

    def test_img_onerror_payload_is_escaped(self):
        payload = "<img src=x onerror=alert(1)>"
        escaped = escape_html(payload)
        self.assertEqual(escaped, "&lt;img src=x onerror=alert(1)&gt;")
        self.assertNotIn("<img", escaped)

    def test_ampersand_and_angle_brackets_are_escaped(self):
        text = "A & B < C > D"
        self.assertEqual(escape_html(text), "A &amp; B &lt; C &gt; D")

    def test_quoted_attributes_and_html_like_text_are_escaped(self):
        payload = '" onmouseover="alert(1)" data-x=\'test\' <a href="x">link</a>'
        escaped = escape_html(payload)
        self.assertNotIn('"', escaped)
        self.assertNotIn("'", escaped)
        self.assertNotIn("<a ", escaped)
        self.assertIn("&quot;", escaped)
        self.assertIn("&#x27;", escaped)
        self.assertIn("&lt;a href=&quot;x&quot;&gt;link&lt;/a&gt;", escaped)

    def test_normal_multilingual_text_unchanged(self):
        normal = "El clima está muy soleado hoy. Temperature is 28 C."
        self.assertEqual(escape_html(normal), normal)

    def test_none_returns_empty_string(self):
        self.assertEqual(escape_html(None), "")


class TestCardRenderingSafety(unittest.TestCase):
    """Verify Tab 1 cluster cards and Tab 3 match cards escape dynamic data."""

    def test_cluster_card_escapes_items_and_keywords(self):
        items = [
            "<script>alert(1)</script>",
            "<img src=x onerror=alert(1)>",
            "A & B < C > D",
            'Quoted "attr" and \'single\'',
            "Normal text record",
        ]
        keywords = ["<script>", 'bad"kw', "normal"]
        rendered = clean_html_for_markdown(
            build_cluster_card_html(group_number=1, items=items, keywords=keywords)
        )

        # Trusted outer structure preserved
        self.assertIn('<div class="group-card">', rendered)
        self.assertIn("Group 1", rendered)
        self.assertIn("(5 matching items)", rendered)

        # Malicious payloads neutralized
        self.assertNotIn("<script>", rendered)
        self.assertNotIn("<img ", rendered)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", rendered)
        self.assertIn("A &amp; B &lt; C &gt; D", rendered)
        self.assertIn("Quoted &quot;attr&quot; and &#x27;single&#x27;", rendered)
        self.assertIn("Normal text record", rendered)
        self.assertIn("#&lt;script&gt;", rendered)
        self.assertIn("#bad&quot;kw", rendered)
        self.assertIn("#normal", rendered)

    def test_match_card_escapes_records_and_overlap_terms(self):
        rendered = clean_html_for_markdown(
            build_match_card_html(
                match_number=2,
                badge_style="badge-high",
                level_text="CRITICAL",
                score=0.95,
                record_a="<script>alert(1)</script>",
                record_b='<img src=x onerror=alert(1)> "A & B < C > D"',
                common_terms="<script>, A & B",
            )
        )

        self.assertIn('<div class="match-card">', rendered)
        self.assertIn("Match #2", rendered)
        self.assertIn("CRITICAL (0.95)", rendered)
        self.assertNotIn("<script>", rendered)
        self.assertNotIn("<img ", rendered)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)
        self.assertIn(
            "&lt;img src=x onerror=alert(1)&gt; &quot;A &amp; B &lt; C &gt; D&quot;",
            rendered,
        )
        self.assertIn("&lt;script&gt;, A &amp; B", rendered)

    def test_match_card_preserves_normal_text_without_corruption(self):
        rendered = clean_html_for_markdown(
            build_match_card_html(
                match_number=1,
                badge_style="badge-medium",
                level_text="MODERATE",
                score=0.84,
                record_a="The weather is very sunny and warm today.",
                record_b="El clima está muy soleado hoy.",
                common_terms="None (Pure Semantic Match)",
            )
        )
        self.assertIn("The weather is very sunny and warm today.", rendered)
        self.assertIn("El clima está muy soleado hoy.", rendered)
        self.assertIn("None (Pure Semantic Match)", rendered)

    def test_match_card_escapes_review_reason_text(self):
        rendered = clean_html_for_markdown(
            build_match_card_html(
                match_number=1,
                badge_style="badge-review",
                level_text="CANDIDATE REVIEW",
                score=0.68,
                record_a="Server migration finished.",
                record_b="Database rollout completed.",
                common_terms="None",
                human_review_recommended=True,
                card_prefix="Candidate Review",
                review_reason_text='<script>alert(1)</script> borderline semantic & lexical corroboration',
            )
        )
        self.assertNotIn("<script>", rendered)
        self.assertIn(
            "Recommended (&lt;script&gt;alert(1)&lt;/script&gt; borderline semantic &amp; lexical corroboration)",
            rendered,
        )
        self.assertIn("Human Review:", rendered)

    def test_subthreshold_candidate_avoids_rounding_up_to_cutoff_and_escapes_fields(self):
        rendered = clean_html_for_markdown(
            build_match_card_html(
                match_number=1,
                badge_style="badge-review",
                level_text="CANDIDATE REVIEW",
                score=0.746995,
                record_a="Sunny day out",
                record_b="Soleado hoy",
                common_terms="None",
                semantic_score=0.746995,
                detected_signals=[],
                human_review_recommended=True,
                card_prefix="Candidate Review",
                review_reason_text="<img src=x> Borderline semantic similarity",
                strength_label="<script>Not Auto-Grouped</script>",
                threshold=0.75,
                is_subthreshold=True,
                side_by_side=True,
            )
        )
        self.assertIn("CANDIDATE REVIEW (0.747)", rendered)
        self.assertNotIn("CANDIDATE REVIEW (0.75)", rendered)
        self.assertIn("0.747", rendered)
        self.assertIn("&lt; 0.75 cutoff", rendered)
        self.assertNotIn("<script>", rendered)
        self.assertNotIn("<img ", rendered)


class TestPyVisGraphSafety(unittest.TestCase):
    """Verify PyVis node labels stay plain for canvas and tooltips are escaped."""

    def test_graph_node_attrs_escapes_tooltip_but_keeps_canvas_label_plain(self):
        text = "A & B < C > D"
        label, title = build_graph_node_attrs(text)
        # Canvas label must not contain HTML entities
        self.assertEqual(label, "A & B < C > D")
        # Tooltip title must be HTML-escaped
        self.assertEqual(title, "A &amp; B &lt; C &gt; D")

    def test_graph_node_truncation_keeps_plain_canvas_label(self):
        long_text = 'A & B "quoted" <tag> with extra trailing text for truncation'
        label, title = build_graph_node_attrs(long_text)
        self.assertEqual(len(label), 30)
        self.assertTrue(label.endswith("..."))
        self.assertNotIn("&amp;", label)
        self.assertIn("&amp;", title)
        self.assertIn("&quot;", title)
        self.assertIn("&lt;tag&gt;", title)

    def test_pyvis_generated_html_escapes_href_and_script_tooltips(self):
        payloads = [
            "<script>alert(1)</script>",
            '<a href="javascript:alert(1)"><img src=x onerror=alert(1)></a>',
            "A & B < C > D",
        ]
        graph = nx.Graph()
        for idx, text in enumerate(payloads):
            label_text, safe_title = build_graph_node_attrs(text)
            graph.add_node(idx, label=label_text, title=safe_title)

        net = Network(height="520px", width="100%", bgcolor="#070A10", font_color="#E2E8F0")
        net.from_nx(graph)
        generated_html = net.generate_html()

        # Verify generated node DataSet JSON carries escaped title strings
        match = re.search(r"nodes = new vis\.DataSet\((.*?)\);", generated_html)
        self.assertIsNotNone(match)
        nodes_data = json.loads(match.group(1))
        titles_by_id = {node["id"]: node["title"] for node in nodes_data}
        labels_by_id = {node["id"]: node["label"] for node in nodes_data}

        self.assertEqual(titles_by_id[0], "&lt;script&gt;alert(1)&lt;/script&gt;")
        self.assertIn("&lt;a href=&quot;javascript:alert(1)&quot;&gt;", titles_by_id[1])
        self.assertNotIn("<img ", titles_by_id[1])
        self.assertEqual(titles_by_id[2], "A &amp; B &lt; C &gt; D")
        self.assertEqual(labels_by_id[2], "A & B < C > D")


class TestAppIntegrationWiring(unittest.TestCase):
    """Verify app.py uses safe helpers and valid syntax without touching graph.html."""

    def test_app_py_syntax_and_helper_wiring(self):
        app_source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(app_source)

        imported_names = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "html_utils"
            for alias in node.names
        }
        self.assertEqual(
            imported_names,
            {
                "build_cluster_card_html",
                "build_csv_row_card_html",
                "build_graph_node_attrs",
                "build_match_card_html",
                "clean_html_for_markdown",
                "escape_html",
            },
        )
        self.assertNotIn("f'<div class=\"group-item\">• {original_data[i]}", app_source)
        self.assertNotIn("f'<span class=\"keyword-badge\">#{kw}", app_source)
        self.assertNotIn("{original_data[i]}</div>", app_source)
        self.assertNotIn("{original_data[j]}</div>", app_source)
        self.assertNotIn("G.add_node(i, label=label_text, title=str(text))", app_source)
        self.assertNotIn("clean_html_for_markdown(ctx['source_name'])", app_source)
        self.assertNotIn('clean_html_for_markdown(ctx["source_name"])', app_source)
        self.assertIn("escape_html(ctx['source_name'])", app_source)


class _FakeCsvUpload:
    """Minimal UploadedFile stand-in for filename XSS regression testing."""

    def __init__(self, name, payload):
        self.name = name
        self._payload = payload
        self.size = len(payload)

    def getvalue(self):
        return self._payload


class TestUploadedFilenameEscaping(unittest.TestCase):
    """Verify SEC-01: uploaded filenames are escaped safely in upload preview and results header."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def _run_csv_and_collect_markdown(self, filename):
        csv_upload = _FakeCsvUpload(
            filename,
            b"Description,Owner\nAlpha record,Alice\nAlpha record,Bob\n",
        )
        embs = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float)

        class FakeModel:
            def encode(self, texts):
                return embs

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            with patch("streamlit.file_uploader", return_value=csv_upload):
                at = AppTest.from_file(str(APP_PATH), default_timeout=30)
                at.run()
                upload_md = "\n".join(m.value for m in at.markdown)
                at.session_state["_w_csv_file"] = csv_upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()
                self.assertEqual(list(at.exception), [])
                results_md = "\n".join(m.value for m in at.markdown)
                return upload_md, results_md

    def test_html_tags_and_script_injection_in_filename_are_escaped(self):
        malicious_names = [
            "<script>alert(1)</script>.csv",
            '<img src=x onerror="alert(1)">.csv',
            "<b>bold</b>_report.csv",
        ]
        for fname in malicious_names:
            with self.subTest(filename=fname):
                upload_md, results_md = self._run_csv_and_collect_markdown(fname)
                expected = escape_html(fname)
                for md_output in (upload_md, results_md):
                    self.assertNotIn("<script>", md_output)
                    self.assertNotIn("<img ", md_output)
                    self.assertNotIn("<b>bold</b>", md_output)
                    self.assertIn(f"<strong>{expected}</strong>", md_output)

    def test_event_handler_quotes_and_special_chars_escaped_without_double_escaping(self):
        fname = 'A & B "Q4" \'Final\' <v2> " onmouseover="alert(1).csv'
        upload_md, results_md = self._run_csv_and_collect_markdown(fname)
        expected = "A &amp; B &quot;Q4&quot; &#x27;Final&#x27; &lt;v2&gt; &quot; onmouseover=&quot;alert(1).csv"
        for md_output in (upload_md, results_md):
            self.assertIn(f"<strong>{expected}</strong>", md_output)
            self.assertNotIn("&amp;amp;", md_output)
            self.assertNotIn("&amp;lt;", md_output)
            self.assertNotIn("&amp;quot;", md_output)
            self.assertNotIn("<v2>", md_output)

    def test_unicode_devanagari_and_normal_filenames_preserved(self):
        legit_names = [
            "मराठी_ग्राहक_डेटा_हिंदी_2026 (Final).csv",
            "customer_records_2026-Q4 (final) v1.2.csv",
        ]
        for fname in legit_names:
            with self.subTest(filename=fname):
                upload_md, results_md = self._run_csv_and_collect_markdown(fname)
                self.assertIn(f"<strong>{fname}</strong>", upload_md)
                self.assertIn(f"<strong>{fname}</strong>", results_md)


if __name__ == "__main__":
    unittest.main()
