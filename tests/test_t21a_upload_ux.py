"""Focused AppTest suite for T-21A Upload Screen User Experience Refinement."""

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


class TestT21AUploadScreenUX(unittest.TestCase):
    """Verify T-21A copy, upload states, replacement/removal, mode switching, and primary action."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_initial_screen_copy_trust_points_and_honest_csv_guidance(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()

        self.assertEqual(list(at.exception), [])
        md = "\n".join(m.value for m in at.markdown)
        self.assertIn("Find duplicate and similar records. Keep control of your data.", md)
        self.assertIn(
            "Upload your files, review duplicate suggestions and conflicting information, then download your cleaned data.",
            md,
        )
        self.assertIn("Original data is preserved", md)
        self.assertIn("You control retention decisions", md)
        self.assertIn("Download cleaned CSV", md)
        self.assertIn("1. Upload Data", md)
        self.assertIn("2. Find Duplicates", md)
        self.assertIn("3. Review", md)
        self.assertIn("4. Download", md)

        # Honest CSV explanation & tip
        self.assertIn("How your CSV is analysed", md)
        self.assertIn("compares text in the first column", md)
        self.assertIn("All other columns are preserved in your results and downloaded files.", md)
        self.assertIn("Tip:", md)

        # No-input context guidance & post-click explanation
        self.assertIn("Upload a CSV file above to enable duplicate detection.", md)
        self.assertIn("After clicking", md)
        self.assertFalse(at.session_state["_analysis_in_progress"])

    def test_csv_upload_preview_counts_replacement_and_removal(self):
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

        # 1) Valid CSV upload shows filename, size, record & column counts, and preview
        with patch("streamlit.file_uploader", return_value=csv_one):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            self.assertEqual(list(at.exception), [])
            md1 = "\n".join(m.value for m in at.markdown)
            self.assertIn("customers_v1.csv", md1)
            self.assertIn("Valid UTF-8 CSV", md1)
            self.assertIn("3 record(s) ready", md1)
            self.assertIn("3 column(s)", md1)
            self.assertIn("Record Preview", md1)
            self.assertIn("#1:</strong> Acme Corp", md1)
            self.assertNotIn("Upload a CSV file above to enable duplicate detection.", md1)

        # 2) File replacement updates filename, counts, and preview cleanly
        with patch("streamlit.file_uploader", return_value=csv_two):
            at_replace = AppTest.from_file(APP_PATH, default_timeout=30)
            at_replace.run()
            self.assertEqual(list(at_replace.exception), [])
            md2 = "\n".join(m.value for m in at_replace.markdown)
            self.assertIn("customers_v2.csv", md2)
            self.assertIn("2 record(s) ready", md2)
            self.assertIn("4 column(s)", md2)
            self.assertIn("Cloud backup invoice", md2)

        # 3) File removal (None) clears status card and preview cleanly
        with patch("streamlit.file_uploader", return_value=None):
            at_removed = AppTest.from_file(APP_PATH, default_timeout=30)
            at_removed.run()
            md3 = "\n".join(m.value for m in at_removed.markdown)
            self.assertNotIn("Record Preview", md3)
            self.assertIn("Upload a CSV file above to enable duplicate detection.", md3)

    def test_invalid_csv_blocks_analysis_and_clears_stale_state_without_stuck_loading(self):
        bad_csv = _FakeUpload("broken.csv", b"col1,col2\n\x00\x01binary")

        with patch("model_utils.SentenceTransformer", side_effect=AssertionError("Must not load model for invalid CSV")), patch(
            "streamlit.file_uploader", return_value=bad_csv
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            self.assertEqual(list(at.exception), [])
            self.assertTrue(any("broken.csv" in e.value for e in at.error))
            md = "\n".join(m.value for m in at.markdown)
            self.assertIn("Action required:", md)

            # Clicking Find Duplicates with invalid file prevents analysis and never gets stuck
            at.session_state["_w_csv_file"] = bad_csv
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()
            self.assertEqual(list(at.exception), [])
            self.assertEqual(at.session_state["active_page"], "Find Duplicates")
            self.assertIsNone(at.session_state["similarity_matrix"])
            self.assertFalse(at.session_state["_analysis_in_progress"])

    def test_mode_switching_pdf_ocr_notice_manual_and_post_success_guidance(self):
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

                # Switch to PDF Document
                at.radio[0].set_value("PDF Document")
                at.run()
                pdf_md = "\n".join(m.value for m in at.markdown)
                self.assertIn("OCR is not implemented", pdf_md)
                self.assertIn("report.pdf", pdf_md)
                self.assertIn("Valid Searchable PDF", pdf_md)
                self.assertIn("1 page(s)", pdf_md)

                # Switch to Manual Text
                at.radio[0].set_value("Manual Text")
                at.run()
                manual_md = "\n".join(m.value for m in at.markdown)
                self.assertIn("Enter or paste records", manual_md)
                self.assertIn("6 record(s) ready", manual_md)

                # Run Manual Text analysis -> succeeds, resets loading flag, shows View Current Results on return
                at.text_area[0].set_value("Alpha line\nAlpha line")
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()
                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.session_state["active_page"], "Analysis Results")
                self.assertFalse(at.session_state["_analysis_in_progress"])

                # Navigate back to upload screen -> guides user back to available results
                next(b for b in at.button if b.label == "DupDetector AI").click()
                at.run()
                self.assertTrue(any(b.label == "View Current Results →" for b in at.button))
                self.assertTrue(any("Previous analysis results are available" in i.value for i in at.info))

    def test_failed_pipeline_never_leaves_loading_state_stuck(self):
        fake_model = Mock()
        fake_model.encode.side_effect = RuntimeError("Simulated inference error")

        with patch("model_utils.SentenceTransformer", return_value=fake_model):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value("Alpha\nBeta")
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertFalse(at.session_state["_analysis_in_progress"])
            self.assertFalse(
                next(b for b in at.button if b.label == "Find Duplicates").disabled
            )
            self.assertTrue(len(at.error) >= 1)


if __name__ == "__main__":
    unittest.main()
