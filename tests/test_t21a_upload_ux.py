"""Focused AppTest suite for T-21A.1 Simplified Upload Screen."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import fitz
import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

APP_PATH = str(REPO_ROOT / "app.py")


class _FakeUpload:
    """Minimal UploadedFile stand-in for AppTest."""

    def __init__(self, name, payload, reported_size=None):
        self.name = name
        self._payload = payload
        self.size = len(payload) if reported_size is None else reported_size

    def getvalue(self):
        return self._payload


class TestT21A1SimplifiedUploadScreen(unittest.TestCase):
    """Verify T-21A.1 minimal layout, header, mode labels, upload states, and analysis gating."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_minimal_initial_screen_copy_header_and_removed_clutter(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()

        self.assertEqual(list(at.exception), [])
        md = "\n".join(m.value for m in at.markdown)

        # New minimal headline, subtitle, dropzone copy, and single trust line
        self.assertIn("Find duplicates in your data", md)
        self.assertIn("Upload. Compare. Review. Download.", md)
        self.assertIn("Drop your CSV file here", md)
        self.assertIn("or click to browse", md)
        self.assertIn("CSV &middot; Maximum 10 MB", md)
        self.assertIn("Your original data stays unchanged.", md)

        # Simplified selector labels
        self.assertEqual(list(at.radio[0].options), ["CSV", "PDF", "Text"])

        # Removed verbose landing-screen clutter
        self.assertNotIn("1. Upload Data", md)
        self.assertNotIn("Original data is preserved", md)
        self.assertNotIn("You control retention decisions", md)
        self.assertNotIn("After clicking", md)
        self.assertNotIn("Tip:", md)

        # CSV first-column info remains accessible in Help and info popover
        self.assertIn("First-column comparison:", md)
        next(b for b in at.button if b.label == "Help").click()
        at.run()
        help_md = "\n".join(m.value for m in at.markdown)
        self.assertIn("How Your CSV Is Analysed", help_md)
        self.assertIn("OCR is not implemented", help_md)

    def test_csv_selected_file_row_collapsible_preview_replacement_and_removal(self):
        csv_one = _FakeUpload(
            "customers_v1.csv",
            (
                "Name,Email,City\n"
                "Acme Corp,a@acme.com,Pune\n"
                "Acme Corp,b@acme.com,Mumbai\n"
                "Northwind LLC,c@nw.com,Delhi\n"
            ).encode("utf-8"),
        )
        csv_two = _FakeUpload(
            "customers_v2.csv",
            (
                "Description,Code,Region,Notes\n"
                "Cloud backup invoice,001,West,Primary\n"
                "Database migration log,002,East,Unique\n"
            ).encode("utf-8"),
        )

        # 1) Valid CSV shows compact selected-file row + collapsible preview
        with patch("streamlit.file_uploader", return_value=csv_one):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            self.assertEqual(list(at.exception), [])
            md1 = "\n".join(m.value for m in at.markdown)
            self.assertIn("customers_v1.csv", md1)
            self.assertIn("Valid UTF-8 CSV", md1)
            self.assertIn("3 record(s) ready", md1)
            self.assertIn("3 col(s)", md1)
            self.assertTrue(
                any(exp.label == "Preview (3 record(s))" for exp in at.expander)
            )
            self.assertIn("#1:</strong> Acme Corp", md1)

        # 2) File replacement updates compact row and preview cleanly
        with patch("streamlit.file_uploader", return_value=csv_two):
            at_replace = AppTest.from_file(APP_PATH, default_timeout=30)
            at_replace.run()
            self.assertEqual(list(at_replace.exception), [])
            md2 = "\n".join(m.value for m in at_replace.markdown)
            self.assertIn("customers_v2.csv", md2)
            self.assertIn("2 record(s) ready", md2)
            self.assertIn("4 col(s)", md2)
            self.assertIn("Cloud backup invoice", md2)

        # 3) File removal (None) removes selected-file row and preview cleanly
        with patch("streamlit.file_uploader", return_value=None):
            at_removed = AppTest.from_file(APP_PATH, default_timeout=30)
            at_removed.run()
            md3 = "\n".join(m.value for m in at_removed.markdown)
            self.assertNotIn("Valid UTF-8 CSV", md3)
            self.assertFalse(any(exp.label.startswith("Preview (") for exp in at_removed.expander))

    def test_invalid_csv_and_empty_input_block_analysis_without_stuck_loading(self):
        bad_csv = _FakeUpload("broken.csv", b"col1,col2\n\x00\x01binary")

        with patch("model_utils.SentenceTransformer", side_effect=AssertionError("Must not load model for invalid CSV")), patch(
            "streamlit.file_uploader", return_value=bad_csv
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            self.assertEqual(list(at.exception), [])
            self.assertTrue(any("broken.csv" in e.value for e in at.error))

            at.session_state["_w_csv_file"] = bad_csv
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()
            self.assertEqual(list(at.exception), [])
            self.assertEqual(at.session_state["active_page"], "Find Duplicates")
            self.assertIsNone(at.session_state["similarity_matrix"])
            self.assertFalse(at.session_state["_analysis_in_progress"])

        # Empty CSV submission without file blocks analysis safely
        with patch("model_utils.SentenceTransformer", side_effect=AssertionError("Must not load model without input")), patch(
            "streamlit.file_uploader", return_value=None
        ):
            at_empty = AppTest.from_file(APP_PATH, default_timeout=30)
            at_empty.run()
            next(b for b in at_empty.button if b.label == "Find Duplicates").click()
            at_empty.run()
            self.assertEqual(list(at_empty.exception), [])
            self.assertEqual(at_empty.session_state["active_page"], "Find Duplicates")
            self.assertTrue(len(at_empty.warning) >= 1)
            self.assertFalse(at_empty.session_state["_analysis_in_progress"])

    def test_mode_switching_pdf_and_manual_text_workflows_work_end_to_end(self):
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "PDF alpha\nPDF alpha")
        pdf_upload = _FakeUpload("report.pdf", doc.tobytes())

        fake_model = Mock()
        fake_model.encode.return_value = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float)

        with patch("model_utils.SentenceTransformer", return_value=fake_model):
            with patch("streamlit.file_uploader", return_value=pdf_upload):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()

                # Switch to PDF
                at.radio[0].set_value("PDF Document")
                at.run()
                pdf_md = "\n".join(m.value for m in at.markdown)
                self.assertIn("Drop your PDF here", pdf_md)
                self.assertIn("Maximum 10 MB &middot; 100 pages &middot; 1,000 lines", pdf_md)
                self.assertIn("scanned/image-only PDFs are not supported", pdf_md)
                self.assertIn("report.pdf", pdf_md)
                self.assertIn("Valid Searchable PDF", pdf_md)

                # Switch to Text (Manual Text) — no file uploader shown
                at.radio[0].set_value("Manual Text")
                at.run()
                self.assertEqual(len(at.get("file_uploader")), 0)
                self.assertEqual(len(at.get("text_area")), 1)
                manual_md = "\n".join(m.value for m in at.markdown)
                self.assertIn("6 record(s) ready", manual_md)

                # Run analysis cleanly
                at.text_area[0].set_value("Alpha line\nAlpha line")
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()
                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.session_state["active_page"], "Analysis Results")
                self.assertFalse(at.session_state["_analysis_in_progress"])


if __name__ == "__main__":
    unittest.main()
