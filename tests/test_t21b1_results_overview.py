import os
import sys
import unittest
from unittest.mock import patch

import fitz
import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_PATH = os.path.join(PROJECT_DIR, "app.py")

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)


class _FakeUpload:
    def __init__(self, name, payload):
        self.name = name
        self._payload = payload
        self.size = len(payload)

    def getvalue(self):
        return self._payload


class TestT21B1ResultsOverview(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(PROJECT_DIR)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_csv_overview_counts_distinctions_navigation_and_review_progress(self):
        """
        Dataset layout (10 original CSV rows):
        - Group 1 (3 records): rows 1, 2, 3 ("Quarterly budget report" x2 + "Quarterly budget summary report")
        - Group 2 (2 records): rows 4, 5 ("Travel expense claim" x2)
        - Confirmed groups = 2; Confirmed individual records = 5 (2 != 5!)
        - Potential Match (1 pair): rows 6 & 7 (cos 0.72)
        - Critical Difference (1 alert): rows 8 & 9 ("Invoice paid USD 100" vs "Invoice paid USD 500")
        - Unique Record (1 record): row 10 ("Database schema migration")
        Total decisions required = 2 groups + 1 potential match + 1 critical diff = 4.
        """
        csv_payload = (
            "Summary,Owner,Amount\n"
            "Quarterly budget report,Alice,1000\n"
            "Quarterly budget report,Bob,1200\n"
            "Quarterly budget summary report,Carol,1300\n"
            "Travel expense claim,Dave,250\n"
            "Travel expense claim,Eve,250\n"
            "Customer onboarding started,Frank,0\n"
            "Client account activation initiated,Grace,0\n"
            "Invoice paid USD 100,Hank,100\n"
            "Invoice paid USD 500,Ivy,500\n"
            "Database schema migration,Jack,0\n"
        ).encode("utf-8")
        csv_upload = _FakeUpload("t21b1_overview.csv", csv_payload)

        v_g1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_g1_var = np.array([0.89, np.sqrt(1 - 0.89**2), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_g2 = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_pot_a = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_pot_b = np.array([0.0, 0.0, 0.0, 0.72, np.sqrt(1 - 0.72**2), 0.0, 0.0, 0.0], dtype=float)
        v_crit_a = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=float)
        v_crit_b = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.93, np.sqrt(1 - 0.93**2), 0.0], dtype=float)
        v_uniq = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=float)

        embeddings = np.vstack([v_g1, v_g1, v_g1_var, v_g2, v_g2, v_pot_a, v_pot_b, v_crit_a, v_crit_b, v_uniq])

        class FakeModel:
            def encode(self, texts):
                return embeddings

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            with patch("streamlit.file_uploader", return_value=csv_upload):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                at.session_state["_w_csv_file"] = csv_upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()

                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.session_state["active_page"], "Analysis Results")

                md = "\n".join(m.value for m in at.markdown)

                # Top heading & supporting copy
                self.assertIn("<h1>Your analysis results</h1>", md)
                self.assertIn("Here's what we found in your data.", md)

                # Overview summary metrics (distinct: 10 total, 2 groups / 5 records, 1 unique, 1 pot pair, 1 crit alert, 4 pending)
                self.assertIn("Total Original Records", md)
                self.assertIn('<div class="overview-value">10</div>', md)
                self.assertIn("Confirmed Duplicate Groups", md)
                self.assertIn('<div class="overview-value">2</div>', md)
                self.assertIn("5 record(s) across 2 group(s)", md)
                self.assertIn("Unique Records", md)
                self.assertIn("Potential Matches", md)
                self.assertIn("Critical Differences", md)
                self.assertIn("Pending Decisions", md)
                self.assertIn('<div class="overview-value">4</div>', md)
                self.assertIn("0 of 4 item(s) completed", md)

                # Review progress breakdown
                self.assertIn("<strong>Items requiring a decision:</strong> 4", md)
                self.assertIn("(2 duplicate group(s), 1 potential-match pair(s), 1 critical-difference alert(s))", md)
                self.assertIn("<strong>Completed:</strong> 0", md)
                self.assertIn("<strong>Pending:</strong> 4", md)

                # 5-section navigation tabs with accurate counts
                self.assertEqual(len(at.tabs), 5)
                tab_labels = [t.label for t in at.tabs]
                self.assertEqual(
                    tab_labels,
                    [
                        "Confirmed Duplicates (2)",
                        "Unique Records (1)",
                        "Potential Matches (1)",
                        "Critical Differences (1)",
                        "Downloads (8)",
                    ],
                )

                # Category explanations match T-21B.1 non-technical copy
                self.assertIn("Records identified as duplicates by the matching system.", md)
                self.assertIn("Records without a confirmed duplicate match.", md)
                self.assertIn("Records that look similar but need your confirmation.", md)
                self.assertIn("Similar records with important differences that need careful review.", md)
                self.assertIn("Download your cleaned data and analysis reports.", md)

                # Downloads rendered once cleanly inside Downloads tab
                self.assertEqual(md.count("Download Results"), 1)
                self.assertIn("Reconciliation Status:", md)
                self.assertIn("Original (10) = Retained (10) + Excluded (0)", md)
                dl_labels = [b.label for b in at.get("download_button")]
                self.assertEqual(len(dl_labels), 8)

                # Make one decision in Group 1 -> Review Progress must update from 0/4 to 1/4 (3 pending)
                next(b for b in at.button if b.label == "Keep this record (#1)").click()
                at.run()
                self.assertEqual(list(at.exception), [])

                md_after = "\n".join(m.value for m in at.markdown)
                self.assertIn("1 of 4 item(s) completed", md_after)
                self.assertIn("<strong>Completed:</strong> 1", md_after)
                self.assertIn("<strong>Pending:</strong> 3", md_after)
                self.assertIn("Original (10) = Retained (8) + Excluded (2)", md_after)

                # Top action buttons remain accessible for Downloads and New Analysis
                next(b for b in at.button if b.label == "Download Reports").click()
                at.run()
                self.assertEqual(at.session_state["active_page"], "Downloads")

    def test_csv_empty_matches_overview_shows_zero_pending_and_all_unique(self):
        csv_payload = (
            "Item,Dept\n"
            "Laptop charger replacement,IT\n"
            "Office pantry restock,Admin\n"
            "Quarterly tax audit,Finance\n"
        ).encode("utf-8")
        csv_upload = _FakeUpload("all_unique.csv", csv_payload)

        embeddings = np.eye(3, dtype=float)

        class FakeModel:
            def encode(self, texts):
                return embeddings

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            with patch("streamlit.file_uploader", return_value=csv_upload):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                at.session_state["_w_csv_file"] = csv_upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()

                self.assertEqual(list(at.exception), [])
                md = "\n".join(m.value for m in at.markdown)
                self.assertIn("<h1>Your analysis results</h1>", md)
                self.assertIn("0 of 0 item(s) completed", md)
                self.assertIn("No items to review", md)
                self.assertIn("<strong>Review Complete:</strong>", md)
                self.assertEqual(
                    [t.label for t in at.tabs],
                    [
                        "Confirmed Duplicates (0)",
                        "Unique Records (3)",
                        "Potential Matches (0)",
                        "Critical Differences (0)",
                        "Downloads (8)",
                    ],
                )
                self.assertIn("Original (3) = Retained (3) + Excluded (0)", md)

    def test_manual_text_and_pdf_overview_adapt_without_misleading_csv_metrics(self):
        embeddings = np.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=float,
        )

        class FakeModel:
            def encode(self, texts):
                return embeddings

        # Manual Text workflow
        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            at_m = AppTest.from_file(APP_PATH, default_timeout=30)
            at_m.run()
            at_m.radio[0].set_value("Manual Text")
            at_m.run()
            at_m.text_area[0].set_value("Record one\nRecord one\nDistinct entry")
            at_m.run()
            next(b for b in at_m.button if b.label == "Find Duplicates").click()
            at_m.run()

            self.assertEqual(list(at_m.exception), [])
            self.assertEqual(at_m.session_state["active_page"], "Analysis Results")
            md_m = "\n".join(m.value for m in at_m.markdown)
            self.assertIn("<h1>Your analysis results</h1>", md_m)
            self.assertIn("Here's what we found in your data.", md_m)
            self.assertIn("Records Analyzed", md_m)
            self.assertIn("Confirmed Duplicate Pairs", md_m)
            self.assertNotIn("Total Original Records", md_m)
            self.assertNotIn("Pending Decisions", md_m)
            self.assertEqual(len(at_m.tabs), 4)

        # PDF Document workflow
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "PDF alpha\nPDF alpha\nPDF beta")
        pdf_upload = _FakeUpload("overview_test.pdf", doc.tobytes())

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            with patch("streamlit.file_uploader", return_value=pdf_upload):
                at_p = AppTest.from_file(APP_PATH, default_timeout=30)
                at_p.run()
                at_p.radio[0].set_value("PDF Document")
                at_p.run()
                at_p.session_state["_w_pdf_file"] = pdf_upload
                next(b for b in at_p.button if b.label == "Find Duplicates").click()
                at_p.run()

                self.assertEqual(list(at_p.exception), [])
                self.assertEqual(at_p.session_state["active_page"], "Analysis Results")
                md_p = "\n".join(m.value for m in at_p.markdown)
                self.assertIn("<h1>Your analysis results</h1>", md_p)
                self.assertIn("overview_test.pdf", md_p)
                self.assertIn("Records Analyzed", md_p)
                self.assertNotIn("Total Original Records", md_p)
                self.assertEqual(len(at_p.tabs), 4)


if __name__ == "__main__":
    unittest.main()
