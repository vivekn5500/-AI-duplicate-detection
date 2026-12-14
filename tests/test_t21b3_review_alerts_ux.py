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

from html_utils import escape_html
from review_utils import (
    CRITICAL_DECISION_KEEP_A,
    CRITICAL_DECISION_KEEP_B,
    CRITICAL_DECISION_KEEP_BOTH,
    CRITICAL_DECISION_PENDING,
    POTENTIAL_DECISION_CONFIRM,
    POTENTIAL_DECISION_LATER,
    POTENTIAL_DECISION_REJECT,
)


class _FakeUpload:
    def __init__(self, name, payload):
        self.name = name
        self._payload = payload
        self.size = len(payload)

    def getvalue(self):
        return self._payload


class TestT21B3PotentialAndCriticalUX(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(PROJECT_DIR)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_multiple_potential_matches_critical_differences_actions_changing_and_persistence(self):
        """
        8-row CSV covering:
        - Potential Match #1 (rows 0, 1): borderline similarity 0.72, multilingual/empty column
        - Potential Match #2 (rows 2, 3): borderline similarity 0.71
        - Critical Difference #1 (rows 4, 5): "Invoice paid USD 100" vs "Invoice paid USD 500" (numeric_difference)
        - Critical Difference #2 (rows 6, 7): "Loan application approved — कर्ज मंजूर" vs "Loan application not approved — कर्ज मंजूर नाही" (negation_polarity_difference)
        """
        csv_payload = (
            "Summary,Owner,Notes\n"
            "Client onboarding call scheduled,Alice,\n"
            "Customer welcome discussion booked,Bob,Follow up — संपर्क\n"
            "Annual office lease renewal review,Carol,Mumbai\n"
            "Yearly workspace rental contract check,Dave,Pune\n"
            "Invoice paid USD 100,Eve,Q1\n"
            "Invoice paid USD 500,Frank,Q2\n"
            "Loan application approved — कर्ज मंजूर,Grace,Branch A\n"
            "Loan application not approved — कर्ज मंजूर,Hank,Branch B\n"
        ).encode("utf-8")
        csv_upload = _FakeUpload("t21b3_alerts.csv", csv_payload)

        # Orthogonal 2D blocks for each of the 4 pairs (total 8 dim)
        v_p1_a = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_p1_b = np.array([0.72, np.sqrt(1 - 0.72**2), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_p2_a = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_p2_b = np.array([0.0, 0.0, 0.71, np.sqrt(1 - 0.71**2), 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_c1_a = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=float)
        v_c1_b = np.array([0.0, 0.0, 0.0, 0.0, 0.94, np.sqrt(1 - 0.94**2), 0.0, 0.0], dtype=float)
        v_c2_a = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=float)
        v_c2_b = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.92, np.sqrt(1 - 0.92**2)], dtype=float)
        embeddings = np.vstack([v_p1_a, v_p1_b, v_p2_a, v_p2_b, v_c1_a, v_c1_b, v_c2_a, v_c2_b])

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

                # Multiple potential matches & critical differences present, only #1 expanded initially
                pot_expanders = [e for e in at.expander if e.label.startswith("Potential Match #")]
                crit_expanders = [e for e in at.expander if e.label.startswith("Critical Difference #")]
                self.assertEqual(len(pot_expanders), 2)
                self.assertEqual(len(crit_expanders), 2)
                self.assertTrue(pot_expanders[0].proto.expanded)
                self.assertFalse(pot_expanders[1].proto.expanded)
                self.assertTrue(crit_expanders[0].proto.expanded)
                self.assertFalse(crit_expanders[1].proto.expanded)

                # Full original records, record numbers, empty cells, Unicode/Devanagari preserved
                self.assertIn("Records #1 & #2", pot_expanders[0].label)
                self.assertIn("Records #5 & #6", crit_expanders[0].label)
                self.assertIn("(empty)", md)
                self.assertIn("Follow up — संपर्क", md)
                self.assertIn("कर्ज मंजूर", md)
                self.assertIn(escape_html("Client onboarding call scheduled"), md)

                # Plain-language conflict explanation + collapsible technical details
                self.assertIn("Different numbers or amounts", md)
                self.assertIn("Opposite meaning or negation", md)
                self.assertIn("<details class=\"tech-details\">", md)
                self.assertIn("Technical conflict details", md)
                self.assertIn("numeric_difference", md)
                self.assertIn("Cosine Similarity", md)

                # Initial pending state: nothing auto-selected, all 8 retained
                self.assertIn("Original (8) = Retained (8) + Excluded (0)", md)
                pot1_radio = next(r for r in at.radio if r.label == "Decision for Potential Match #1")
                self.assertEqual(pot1_radio.value, POTENTIAL_DECISION_LATER)
                crit1_radio = next(r for r in at.radio if r.label == "Explicit decision for Critical Difference #1")
                self.assertEqual(crit1_radio.value, CRITICAL_DECISION_PENDING)

                # Confirm Potential Match #1 without choosing A or B yet -> must NOT auto-select or exclude!
                pot1_radio.set_value(POTENTIAL_DECISION_CONFIRM)
                at.run()
                pot1_keep = next(r for r in at.radio if r.label == "Which record to keep for Potential Match #1")
                self.assertEqual(pot1_keep.value, "undecided")
                md_pot_undecided = "\n".join(m.value for m in at.markdown)
                self.assertIn("Confirmed as duplicates, but no record selected to retain yet", md_pot_undecided)
                self.assertIn("Original (8) = Retained (8) + Excluded (0)", md_pot_undecided)

                # Pick Record A (#1) for Potential Match #1 -> Excluded (1), feedback clear, advances focus to #2
                pot1_keep.set_value("keep_a")
                at.run()
                md_pot1_a = "\n".join(m.value for m in at.markdown)
                self.assertIn("<strong>Selected for retention:</strong> Records #1", md_pot1_a)
                self.assertIn("<strong>Listed as excluded:</strong> Records #2", md_pot1_a)
                self.assertIn("You can change this decision at any time before final export.", md_pot1_a)
                self.assertIn("Original (8) = Retained (7) + Excluded (1)", md_pot1_a)
                pot_expanders_after = [e for e in at.expander if e.label.startswith("Potential Match #")]
                self.assertFalse(pot_expanders_after[0].proto.expanded)
                self.assertTrue(pot_expanders_after[1].proto.expanded)

                # Change Potential Match #1 from keep_a to keep_b (#2 retained, #1 excluded)
                pot1_keep = next(r for r in at.radio if r.label == "Which record to keep for Potential Match #1")
                pot1_keep.set_value("keep_b")
                at.run()
                md_pot1_b = "\n".join(m.value for m in at.markdown)
                self.assertIn("<strong>Selected for retention:</strong> Records #2", md_pot1_b)
                self.assertIn("<strong>Listed as excluded:</strong> Records #1", md_pot1_b)
                self.assertIn("Original (8) = Retained (7) + Excluded (1)", md_pot1_b)

                # Reject Potential Match #2 -> both retained
                next(r for r in at.radio if r.label == "Decision for Potential Match #2").set_value(
                    POTENTIAL_DECISION_REJECT
                )
                at.run()
                md_pot2_rej = "\n".join(m.value for m in at.markdown)
                self.assertIn("<strong>Saved decision:</strong> Reject the match", md_pot2_rej)
                self.assertIn("Original (8) = Retained (7) + Excluded (1)", md_pot2_rej)

                # Critical Difference #1: Keep both -> all retained; change to Keep B (#6 retained, #5 excluded)
                crit1_radio = next(r for r in at.radio if r.label == "Explicit decision for Critical Difference #1")
                crit1_radio.set_value(CRITICAL_DECISION_KEEP_BOTH)
                at.run()
                self.assertIn(
                    "<strong>Saved decision:</strong> Keep both records separately",
                    "\n".join(m.value for m in at.markdown),
                )
                crit_expanders_after = [e for e in at.expander if e.label.startswith("Critical Difference #")]
                self.assertFalse(crit_expanders_after[0].proto.expanded)
                self.assertTrue(crit_expanders_after[1].proto.expanded)

                crit1_radio = next(r for r in at.radio if r.label == "Explicit decision for Critical Difference #1")
                crit1_radio.set_value(CRITICAL_DECISION_KEEP_B)
                at.run()
                md_crit1_b = "\n".join(m.value for m in at.markdown)
                self.assertIn("<strong>Selected for retention:</strong> Records #6", md_crit1_b)
                self.assertIn("<strong>Listed as excluded:</strong> Records #5", md_crit1_b)

                # Critical Difference #2: Resolve with Record A (#7 retained, #8 excluded)
                crit2_radio = next(r for r in at.radio if r.label == "Explicit decision for Critical Difference #2")
                crit2_radio.set_value(CRITICAL_DECISION_KEEP_A)
                at.run()
                md_all_decided = "\n".join(m.value for m in at.markdown)
                # Exclusions: #1 (from Pot 1 keep_b), #5 (from Crit 1 keep_b), #8 (from Crit 2 keep_a) = 3 excluded, 5 retained
                self.assertIn("Original (8) = Retained (5) + Excluded (3)", md_all_decided)
                self.assertIn("All Decisions Complete", md_all_decided)

                # Session persistence across Downloads navigation & back
                next(b for b in at.button if b.label == "Download Reports").click()
                at.run()
                self.assertEqual(at.session_state["active_page"], "Downloads")
                next(b for b in at.button if "Back to Results" in b.label).click()
                at.run()
                self.assertEqual(list(at.exception), [])
                md_back = "\n".join(m.value for m in at.markdown)
                self.assertIn("Original (8) = Retained (5) + Excluded (3)", md_back)
                self.assertEqual(
                    at.session_state["csv_review_decisions"]["potential_matches"][(0, 1)]["kept_row_indices"],
                    (1,),
                )
                self.assertEqual(
                    at.session_state["csv_review_decisions"]["potential_matches"][(2, 3)]["decision"],
                    POTENTIAL_DECISION_REJECT,
                )
                self.assertEqual(
                    at.session_state["csv_review_decisions"]["critical_differences"][(4, 5)]["decision"],
                    CRITICAL_DECISION_KEEP_B,
                )
                self.assertEqual(
                    at.session_state["csv_review_decisions"]["critical_differences"][(6, 7)]["decision"],
                    CRITICAL_DECISION_KEEP_A,
                )

    def test_manual_text_and_pdf_regressions_after_t21b3(self):
        embeddings = np.array(
            [
                [1.0, 0.0],
                [0.72, np.sqrt(1 - 0.72**2)],
            ],
            dtype=float,
        )

        class FakeModel:
            def encode(self, texts):
                return embeddings

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            at_m = AppTest.from_file(APP_PATH, default_timeout=30)
            at_m.run()
            at_m.radio[0].set_value("Manual Text")
            at_m.run()
            at_m.text_area[0].set_value("Invoice paid USD 100\nInvoice paid USD 500")
            at_m.run()
            next(b for b in at_m.button if b.label == "Find Duplicates").click()
            at_m.run()
            self.assertEqual(list(at_m.exception), [])
            self.assertEqual(at_m.session_state["active_page"], "Analysis Results")

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "First item check\nSecond entry review")
        pdf_upload = _FakeUpload("t21b3_reg.pdf", doc.tobytes())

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
