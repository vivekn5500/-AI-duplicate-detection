"""Focused regression tests for T-23 DEF-03: Consistent New Analysis navigation in Manual/PDF."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

PROJECT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = str(PROJECT_DIR / "app.py")

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


class _FakeUpload:
    def __init__(self, name, payload):
        self.name = name
        self._payload = payload
        self.size = len(payload)

    def getvalue(self):
        return self._payload


class TestDef03ManualAndPdfNewAnalysisNav(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(PROJECT_DIR)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_manual_results_shows_new_analysis_and_returns_to_upload_screen(self):
        embs = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float)

        class FakeModel:
            def encode(self, texts):
                return embs

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value("Record A\nRecord A")
            at.run()
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertEqual(at.session_state["active_page"], "Analysis Results")
            labels = [b.label for b in at.button]
            self.assertIn("Review Results", labels)
            self.assertIn("New Analysis", labels)
            self.assertIn("Download Reports", labels)

            next(b for b in at.button if b.label == "New Analysis").click()
            at.run()
            self.assertEqual(list(at.exception), [])
            self.assertEqual(at.session_state["active_page"], "Find Duplicates")

    def test_pdf_results_shows_new_analysis_and_returns_to_upload_screen(self):
        embs = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float)

        class FakeModel:
            def encode(self, texts):
                return embs

        doc = fitz.open()
        doc.new_page().insert_text((72, 72), "PDF row one\nPDF row one")
        pdf_upload = _FakeUpload("nav_test.pdf", doc.tobytes())
        doc.close()

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            with patch("streamlit.file_uploader", return_value=pdf_upload):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                at.radio[0].set_value("PDF Document")
                at.run()
                at.session_state["_w_pdf_file"] = pdf_upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()

                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.session_state["active_page"], "Analysis Results")
                labels = [b.label for b in at.button]
                self.assertIn("Review Results", labels)
                self.assertIn("New Analysis", labels)
                self.assertIn("Download Reports", labels)

                next(b for b in at.button if b.label == "New Analysis").click()
                at.run()
                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.session_state["active_page"], "Find Duplicates")


if __name__ == "__main__":
    unittest.main()
