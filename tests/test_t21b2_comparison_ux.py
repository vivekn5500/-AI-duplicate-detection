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

from html_utils import build_csv_row_card_html, escape_html
from review_utils import (
    GROUP_ACTION_KEEP_ALL,
    GROUP_ACTION_KEEP_MULTIPLE,
    GROUP_ACTION_KEEP_ONE,
    GROUP_ACTION_NOT_DUPLICATES,
    GROUP_ACTION_PENDING,
    build_csv_review_plan,
)
from upload_utils import parse_csv_bytes_with_dataset


class _FakeUpload:
    def __init__(self, name, payload):
        self.name = name
        self._payload = payload
        self.size = len(payload)

    def getvalue(self):
        return self._payload


class TestT21B2ComparisonHelpers(unittest.TestCase):
    def test_row_card_preserves_unicode_empty_long_text_and_differing_columns(self):
        long_desc = (
            "Comprehensive quarterly financial audit report including Hindi "
            "हिंदी विवरण and Marathi मराठी नोंद across regional offices — "
            "verify complete full text remains readable without any ellipsis truncation."
        )
        csv_bytes = (
            "Title,Region,Notes\n"
            f"\"{long_desc}\",Mumbai,\n"
            f"\"{long_desc}\",Pune,Reviewed by accounts\n"
        ).encode("utf-8")
        dataset = parse_csv_bytes_with_dataset(csv_bytes)
        html_a = build_csv_row_card_html(
            dataset.rows[0],
            dataset.headers,
            status_text="Decision pending",
            badge_class="badge-review",
            differing_col_indices={1, 2},
            is_retained=False,
        )
        self.assertIn("Record #1", html_a)
        self.assertIn(long_desc, html_a)
        self.assertIn("हिंदी विवरण", html_a)
        self.assertIn("मराठी नोंद", html_a)
        self.assertIn("(empty)", html_a)
        self.assertIn("csv-field-diff", html_a)
        self.assertIn("Differs", html_a)
        self.assertNotIn("Critical", html_a)

        html_b_retained = build_csv_row_card_html(
            dataset.rows[1],
            dataset.headers,
            status_text="Selected to retain",
            badge_class="badge-high",
            differing_col_indices={1, 2},
            is_retained=True,
        )
        self.assertIn("csv-row-card-retained", html_b_retained)
        self.assertIn("Selected to retain", html_b_retained)

    def test_review_plan_handles_single_two_and_multi_record_groups_gracefully(self):
        csv_bytes = (
            "Item,Owner\n"
            "Alpha entry,A\n"
            "Alpha entry,B\n"
            "Alpha entry,C\n"
            "Beta entry,D\n"
            "Beta entry,E\n"
            "Singleton item,F\n"
        ).encode("utf-8")
        dataset = parse_csv_bytes_with_dataset(csv_bytes)
        sim = np.eye(6, dtype=float)
        sim[0, 1] = sim[1, 0] = 1.0
        sim[0, 2] = sim[2, 0] = 1.0
        sim[1, 2] = sim[2, 1] = 1.0
        sim[3, 4] = sim[4, 3] = 0.96

        plan = build_csv_review_plan(
            csv_dataset=dataset,
            record_indices=[0, 1, 2, 3, 4, 5],
            groups=[[0, 1, 2], [3, 4], [5]],
            raw_similarity_matrix=sim,
            similarity_matrix=sim,
        )
        self.assertEqual(len(plan.confirmed_groups), 3)
        self.assertEqual(len(plan.confirmed_groups[0].rows), 3)
        self.assertEqual(len(plan.confirmed_groups[1].rows), 2)
        self.assertEqual(len(plan.confirmed_groups[2].rows), 1)
        self.assertEqual(plan.confirmed_groups[2].pair_details, ())


class TestT21B2LiveComparisonUX(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(PROJECT_DIR)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_confirmed_groups_comparison_focus_actions_feedback_persistence_and_reconciliation(self):
        long_unicode_text = (
            "Enterprise cloud server renewal agreement — सेवा नवीनीकरण करार — "
            "complete multi-line scope covering Mumbai & Pune branches with full audit trail."
        )
        csv_payload = (
            "Description,Owner,Department,Notes\n"
            f"\"{long_unicode_text}\",Alice,Finance,\n"
            f"\"{long_unicode_text}\",Bob,Finance,Updated billing contact\n"
            "\"Enterprise cloud server renewal\",Carol,IT,Pending sign-off\n"
            "Office stationery purchase,Dave,Admin,Q1\n"
            "Office stationery purchase,Eve,Admin,Q2\n"
            "Unique server decommissioning,Frank,IT,\n"
        ).encode("utf-8")
        csv_upload = _FakeUpload("t21b2_groups.csv", csv_payload)

        v_g1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        v_g1_var = np.array([0.88, 0.0, np.sqrt(1 - 0.88**2), 0.0], dtype=float)
        v_g2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=float)
        v_uniq = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        embeddings = np.vstack([v_g1, v_g1, v_g1_var, v_g2, v_g2, v_uniq])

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

                # Compact multi-group expander navigation: Group 1 expanded, Group 2 collapsed
                group_expanders = [e for e in at.expander if e.label.startswith("Duplicate Group #")]
                self.assertEqual(len(group_expanders), 2)
                self.assertTrue(group_expanders[0].proto.expanded)
                self.assertFalse(group_expanders[1].proto.expanded)
                self.assertIn("Duplicate Group #1 (3 records)", group_expanders[0].label)
                self.assertIn("Original records #1, #2, #3", group_expanders[0].label)
                self.assertIn("Decision pending", group_expanders[0].label)
                self.assertIn("Duplicate Group #2 (2 records)", group_expanders[1].label)
                self.assertIn("Original records #4, #5", group_expanders[1].label)

                # Side-by-side full-row content: Unicode, empty cell, long text without truncation
                self.assertIn(escape_html(long_unicode_text), md)
                self.assertIn("सेवा नवीनीकरण करार", md)
                self.assertIn("(empty)", md)
                self.assertIn("Differs", md)
                self.assertIn("<strong>Differing columns:</strong> Description, Owner, Department, Notes", md)

                # Plain-language match explanation + collapsible technical details
                self.assertIn("<strong>Why these records were matched:</strong>", md)
                self.assertIn("<details class=\"tech-details\">", md)
                self.assertIn("Technical match details", md)
                self.assertIn("Cosine Similarity", md)

                # Responsive styles rendered
                self.assertIn("@media (max-width: 768px)", md)
                self.assertIn("overflow-wrap: anywhere;", md)

                # Unresolved-by-default check: neither Group 1 nor Group 2 has auto-selected records
                g1_radio = next(r for r in at.radio if r.label == "Decision for Duplicate Group #1")
                self.assertEqual(g1_radio.value, GROUP_ACTION_PENDING)
                self.assertEqual(at.session_state["csv_review_decisions"]["groups"], {})
                self.assertIn("Original (6) = Retained (6) + Excluded (0)", md)

                # Switch Group 1 to Keep one record -> MUST remain undecided until user chooses one record
                g1_radio.set_value(GROUP_ACTION_KEEP_ONE)
                at.run()
                one_radio = next(r for r in at.radio if r.label == "Select the one record to keep in Group #1")
                self.assertIsNone(one_radio.value)
                md_incomplete = "\n".join(m.value for m in at.markdown)
                self.assertIn("Selection incomplete", md_incomplete)
                self.assertIn("Original (6) = Retained (6) + Excluded (0)", md_incomplete)

                # Pick Record #2 in Group 1 -> saves decision, shows feedback & advances focus to Group 2
                one_radio.set_value(1)
                at.run()
                md_g1_saved = "\n".join(m.value for m in at.markdown)
                self.assertIn("<strong>Saved decision:</strong> Keep one record", md_g1_saved)
                self.assertIn("<strong>Selected for retention:</strong> Records #2", md_g1_saved)
                self.assertIn("<strong>Listed as excluded:</strong> Records #1, #3", md_g1_saved)
                self.assertIn("not permanently deleted", md_g1_saved)
                self.assertIn("You can change this decision at any time before final export.", md_g1_saved)
                self.assertIn("Original (6) = Retained (4) + Excluded (2)", md_g1_saved)

                # Focus automatically advanced to pending Group #2
                group_expanders_after = [e for e in at.expander if e.label.startswith("Duplicate Group #")]
                self.assertFalse(group_expanders_after[0].proto.expanded)
                self.assertTrue(group_expanders_after[1].proto.expanded)

                # Change saved Group 1 decision to Keep multiple records (#1 and #3)
                g1_radio = next(r for r in at.radio if r.label == "Decision for Duplicate Group #1")
                g1_radio.set_value(GROUP_ACTION_KEEP_MULTIPLE)
                at.run()
                next(c for c in at.checkbox if c.label == "Keep Record #1").set_value(True)
                next(c for c in at.checkbox if c.label == "Keep Record #3").set_value(True)
                at.run()
                md_multi = "\n".join(m.value for m in at.markdown)
                self.assertIn("<strong>Saved decision:</strong> Keep multiple records", md_multi)
                self.assertIn("<strong>Selected for retention:</strong> Records #1, #3", md_multi)
                self.assertIn("<strong>Listed as excluded:</strong> Records #2", md_multi)
                self.assertIn("Original (6) = Retained (5) + Excluded (1)", md_multi)

                # Group 2: Keep all records, then switch to Not duplicates
                g2_radio = next(r for r in at.radio if r.label == "Decision for Duplicate Group #2")
                g2_radio.set_value(GROUP_ACTION_KEEP_ALL)
                at.run()
                self.assertIn(
                    "<strong>Saved decision:</strong> Keep all records",
                    "\n".join(m.value for m in at.markdown),
                )

                g2_radio = next(r for r in at.radio if r.label == "Decision for Duplicate Group #2")
                g2_radio.set_value(GROUP_ACTION_NOT_DUPLICATES)
                at.run()
                self.assertIn(
                    "<strong>Saved decision:</strong> These are not duplicates",
                    "\n".join(m.value for m in at.markdown),
                )

                # Persistence across navigation to Downloads page and back to Analysis Results
                next(b for b in at.button if b.label == "Download Reports").click()
                at.run()
                self.assertEqual(at.session_state["active_page"], "Downloads")
                next(b for b in at.button if "Back to Results" in b.label).click()
                at.run()
                self.assertEqual(at.session_state["active_page"], "Analysis Results")
                md_back = "\n".join(m.value for m in at.markdown)
                self.assertIn("<strong>Saved decision:</strong> Keep multiple records", md_back)
                self.assertIn("<strong>Saved decision:</strong> These are not duplicates", md_back)
                self.assertIn("Original (6) = Retained (5) + Excluded (1)", md_back)

    def test_manual_text_and_pdf_regressions_after_t21b2(self):
        embeddings = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float)

        class FakeModel:
            def encode(self, texts):
                return embeddings

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            at_m = AppTest.from_file(APP_PATH, default_timeout=30)
            at_m.run()
            at_m.radio[0].set_value("Manual Text")
            at_m.run()
            at_m.text_area[0].set_value("Same entry\nSame entry")
            at_m.run()
            next(b for b in at_m.button if b.label == "Find Duplicates").click()
            at_m.run()
            self.assertEqual(list(at_m.exception), [])
            self.assertEqual(at_m.session_state["active_page"], "Analysis Results")

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "PDF entry\nPDF entry")
        pdf_upload = _FakeUpload("t21b2_reg.pdf", doc.tobytes())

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
