"""Focused regression tests for T-23 DEF-01: 6-tile overview grid responsive layout."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

PROJECT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_DIR / "app.py"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


class _FakeUpload:
    def __init__(self, name, payload):
        self.name = name
        self._payload = payload
        self.size = len(payload)

    def getvalue(self):
        return self._payload


class TestDef01OverviewGridLayout(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(PROJECT_DIR)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_overview_grid_css_avoids_five_plus_one_wrapping_and_has_responsive_breakpoints(self):
        source = APP_PATH.read_text(encoding="utf-8")
        self.assertIn("grid-template-columns: repeat(6, minmax(0, 1fr));", source)
        self.assertNotIn("repeat(auto-fit, minmax(175px, 1fr))", source)
        self.assertIn("@media (max-width: 1024px)", source)
        self.assertIn("grid-template-columns: repeat(3, minmax(0, 1fr));", source)
        self.assertIn("@media (max-width: 640px)", source)
        self.assertIn("grid-template-columns: repeat(2, minmax(0, 1fr));", source)

    def test_overview_renders_all_six_tiles_inside_overview_grid(self):
        csv_upload = _FakeUpload(
            "layout_test.csv",
            b"Desc,Owner\nItem one,Alice\nItem one,Bob\nDistinct item,Carol\n",
        )
        embs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=float)

        class FakeModel:
            def encode(self, texts):
                return embs

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            with patch("streamlit.file_uploader", return_value=csv_upload):
                at = AppTest.from_file(str(APP_PATH), default_timeout=30)
                at.run()
                at.session_state["_w_csv_file"] = csv_upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()

                self.assertEqual(list(at.exception), [])
                md = "\n".join(m.value for m in at.markdown)
                self.assertEqual(md.count('<div class="overview-tile'), 6)
                self.assertIn('<div class="overview-grid">', md)


if __name__ == "__main__":
    unittest.main()
