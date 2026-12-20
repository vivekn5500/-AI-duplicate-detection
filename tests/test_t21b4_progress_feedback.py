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

from review_utils import (
    CRITICAL_DECISION_KEEP_A,
    CRITICAL_DECISION_KEEP_BOTH,
    GROUP_ACTION_KEEP_ONE,
    POTENTIAL_DECISION_CONFIRM,
    POTENTIAL_DECISION_REJECT,
    ReconciliationError,
)


class _FakeUpload:
    def __init__(self, name, payload):
        self.name = name
        self._payload = payload
        self.size = len(payload)

    def getvalue(self):
        return self._payload


class TestT21B4ProgressFeedbackAndReadiness(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(PROJECT_DIR)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_zero_review_items_shows_no_items_to_review_and_ready_to_download(self):
        csv_payload = (
            "Task,Owner\n"
            "Network switch replacement,Alice\n"
            "Annual compliance training,Bob\n"
        ).encode("utf-8")
        csv_upload = _FakeUpload("zero_items.csv", csv_payload)
        embeddings = np.eye(2, dtype=float)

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
                self.assertIn("<strong>Review Complete:</strong>", md)
                self.assertIn("No items to review", md)
                self.assertIn("Data Safety Status: Reconciled &amp; ready to download", md)
                self.assertEqual(md.count("No items to review"), 4)  # progress + 3 review tabs
                self.assertEqual(len(at.get("download_button")), 8)

    def test_progress_transitions_section_statuses_feedback_readiness_and_blocked_exports(self):
        """
        9-row dataset:
        - Group 1 (rows 0, 1): duplicate group
        - Group 2 (rows 2, 3): duplicate group
        - Potential Match #1 (rows 4, 5): 0.72 similarity
        - Critical Difference #1 (rows 6, 7): USD 100 vs USD 500
        - Unique row 8
        Total decisions required = 2 groups + 1 pair + 1 alert = 4.
        """
        csv_payload = (
            "Summary,Owner\n"
            "Monthly payroll processing,Alice\n"
            "Monthly payroll processing,Bob\n"
            "Office printer maintenance,Carol\n"
            "Office printer maintenance,Dave\n"
            "Client onboarding started,Eve\n"
            "Customer welcome call scheduled,Frank\n"
            "Vendor invoice USD 100,Grace\n"
            "Vendor invoice USD 500,Hank\n"
            "Warehouse audit completed,Ivy\n"
        ).encode("utf-8")
        csv_upload = _FakeUpload("progress_flow.csv", csv_payload)

        v_g1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_g2 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_pa = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_pb = np.array([0.0, 0.0, 0.72, np.sqrt(1 - 0.72**2), 0.0, 0.0, 0.0], dtype=float)
        v_ca = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=float)
        v_cb = np.array([0.0, 0.0, 0.0, 0.0, 0.94, np.sqrt(1 - 0.94**2), 0.0], dtype=float)
        v_uq = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=float)
        embeddings = np.vstack([v_g1, v_g1, v_g2, v_g2, v_pa, v_pb, v_ca, v_cb, v_uq])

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

                # 1) No decisions completed yet: 0/4 (0%), all sections Not started,
                #    unresolved kept by default, downloads STILL accessible because reconciliation passes!
                md0 = "\n".join(m.value for m in at.markdown)
                self.assertIn("<strong>0%</strong> (0 of 4 item(s) decided", md0)
                self.assertIn("2 duplicate group(s), 1 potential-match pair(s), 1 critical-difference alert(s)", md0)
                self.assertIn("Not started", md0)
                self.assertIn("Unreviewed records are kept in your cleaned dataset by default", md0)
                self.assertIn("Data Safety Status: Reconciled &amp; ready to download", md0)
                self.assertIn("Downloads are available now even while some decisions remain pending.", md0)
                self.assertIn("Original (9) = Retained (9) + Excluded (0)", md0)
                self.assertEqual(len(at.get("download_button")), 8)

                # 2) Partial review: keep Record #1 in Group 1 -> Group 1 resolved, Group 2 pending (In progress)
                next(b for b in at.button if b.label == "Keep this record (#1)").click()
                at.run()
                md1 = "\n".join(m.value for m in at.markdown)
                self.assertIn("<strong>25%</strong> (1 of 4 item(s) decided", md1)
                self.assertIn("In progress", md1)
                self.assertIn("1 completed · 1 pending", md1)
                # Consistent feedback fields on Group 1
                self.assertIn("<strong>Saved decision:</strong> Keep one record", md1)
                self.assertIn("<strong>Records affected:</strong> Records #1, #2", md1)
                self.assertIn("<strong>Selected for retention:</strong> Records #1", md1)
                self.assertIn("<strong>Listed as excluded:</strong> Records #2", md1)
                self.assertIn("<strong>Outcome:</strong> Only the chosen record stays in the cleaned dataset", md1)
                self.assertIn("Original (9) = Retained (8) + Excluded (1)", md1)

                # Change Group 1 decision to Keep Record #2 -> feedback updates, reconciliation remains valid
                next(b for b in at.button if b.label == "Keep this record (#2)").click()
                at.run()
                md_chg = "\n".join(m.value for m in at.markdown)
                self.assertIn("<strong>Selected for retention:</strong> Records #2", md_chg)
                self.assertIn("<strong>Listed as excluded:</strong> Records #1", md_chg)
                self.assertIn("Original (9) = Retained (8) + Excluded (1)", md_chg)

                # Resolve Group 2, Potential Match #1, Critical Difference #1 -> 100% Completed across all sections
                next(b for b in at.button if b.label == "Keep this record (#3)").click()
                at.run()
                next(r for r in at.radio if r.label == "Decision for Potential Match #1").set_value(
                    POTENTIAL_DECISION_CONFIRM
                )
                at.run()
                next(r for r in at.radio if r.label == "Which record to keep for Potential Match #1").set_value(
                    "keep_a"
                )
                at.run()
                next(r for r in at.radio if r.label == "Explicit decision for Critical Difference #1").set_value(
                    CRITICAL_DECISION_KEEP_BOTH
                )
                at.run()

                md_done = "\n".join(m.value for m in at.markdown)
                self.assertIn("<strong>100%</strong> (4 of 4 item(s) decided", md_done)
                self.assertIn("<strong>All Decisions Complete:</strong>", md_done)
                self.assertIn("2 duplicate group(s), 1 potential-match pair(s), 1 critical-difference alert(s)", md_done)
                self.assertIn("All records are verified and ready to download.", md_done)
                self.assertIn("Original (9) = Retained (6) + Excluded (3)", md_done)
                self.assertIn("<strong>Outcome:</strong> Both records remain kept separately in your cleaned dataset.", md_done)

                # Persist across Downloads navigation
                next(b for b in at.button if b.label == "Download Reports").click()
                at.run()
                self.assertEqual(at.session_state["active_page"], "Downloads")
                next(b for b in at.button if "Back to Results" in b.label).click()
                at.run()
                self.assertIn("<strong>100%</strong> (4 of 4 item(s) decided", "\n".join(m.value for m in at.markdown))

                # 3) If reconciliation fails -> readiness shows Verification failed AND downloads are blocked!
                with patch(
                    "export_utils.reconcile_csv_decisions",
                    side_effect=ReconciliationError("Synthetic parity failure"),
                ):
                    at.run()
                    self.assertEqual(list(at.exception), [])
                    md_err = "\n".join(m.value for m in at.markdown)
                    self.assertIn("Data Safety Status: Verification failed (downloads blocked)", md_err)
                    self.assertNotIn("ready to download", md_err)
                    self.assertTrue(any("Export blocked" in e.value for e in at.error))
                    self.assertEqual(len(at.get("download_button")), 0)

    def test_manual_text_and_pdf_regressions_after_t21b4(self):
        embeddings = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float)

        class FakeModel:
            def encode(self, texts):
                return embeddings

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            at_m = AppTest.from_file(APP_PATH, default_timeout=30)
            at_m.run()
            at_m.radio[0].set_value("Manual Text")
            at_m.run()
            at_m.text_area[0].set_value("Check item\nCheck item")
            at_m.run()
            next(b for b in at_m.button if b.label == "Find Duplicates").click()
            at_m.run()
            self.assertEqual(list(at_m.exception), [])
            self.assertEqual(at_m.session_state["active_page"], "Analysis Results")

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "PDF row one\nPDF row one")
        pdf_upload = _FakeUpload("t21b4_reg.pdf", doc.tobytes())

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


if __name__ == "__main__":
    unittest.main()
