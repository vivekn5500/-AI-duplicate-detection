"""Focused regression tests for T-19 user-first redesign and CSV report exports."""

import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from export_utils import (
    build_analysis_summary_report,
    build_critical_differences_report,
    build_duplicate_records_report,
    build_potential_matches_report,
    dataframe_to_csv_bytes,
)
from upload_utils import (
    UploadValidationError,
    parse_csv_bytes,
    parse_pdf_bytes,
    parse_pdf_bytes_with_metadata,
)

APP_PATH = REPO_ROOT / "app.py"


class TestExportReportBuilders(unittest.TestCase):
    """Verify CSV report generation preserves original records, indices, and immutability."""

    def test_reports_preserve_original_text_positions_and_source_without_mutating_inputs(self):
        original_data = [
            "Invoice #101 for Acme Corp",
            "Invoice #101 for Acme Corp",
            "Server upgrade completed Friday",
            "Server migration finished Friday",
            "Annual fee USD 1,200",
            "Annual fee USD 2,500",
        ]
        snapshot = list(original_data)
        record_indices = [1, 3, 4, 6, 8, 9]
        raw_sim = np.array(
            [
                [1.0, 1.0, 0.1, 0.1, 0.1, 0.1],
                [1.0, 1.0, 0.1, 0.1, 0.1, 0.1],
                [0.1, 0.1, 1.0, 0.72, 0.1, 0.1],
                [0.1, 0.1, 0.72, 1.0, 0.1, 0.1],
                [0.1, 0.1, 0.1, 0.1, 1.0, 0.91],
                [0.1, 0.1, 0.1, 0.1, 0.91, 1.0],
            ],
            dtype=float,
        )
        groups = [[0, 1]]
        detailed_pairs = [(0, 1, 1.0)]
        candidate_pairs = [
            {
                "i": 2,
                "j": 3,
                "semantic_score": 0.72,
                "hybrid_score": 0.72,
                "reason": "Borderline semantic similarity with zero critical conflicts",
            }
        ]
        blocked_pairs = [
            {
                "i": 4,
                "j": 5,
                "semantic_score": 0.91,
                "hybrid_score": 0.61,
                "analysis": {
                    "detected_signals": [
                        {
                            "signal_type": "numeric_difference",
                            "detail_a": "1200",
                            "detail_b": "2500",
                        }
                    ],
                    "risk_flags": ["numeric_difference: 1200 != 2500"],
                },
            }
        ]

        df_dups = build_duplicate_records_report(
            original_data,
            groups,
            detailed_pairs,
            raw_sim,
            record_indices=record_indices,
            source_name="invoices.csv",
        )
        df_cand = build_potential_matches_report(
            original_data,
            candidate_pairs,
            threshold=0.75,
            record_indices=record_indices,
            source_name="invoices.csv",
        )
        df_crit = build_critical_differences_report(
            original_data,
            blocked_pairs,
            record_indices=record_indices,
            source_name="invoices.csv",
        )
        df_summary = build_analysis_summary_report(
            total_records=len(original_data),
            total_groups=len(groups),
            total_matches=len(detailed_pairs),
            potential_matches_count=len(candidate_pairs),
            critical_differences_count=len(blocked_pairs),
            threshold=0.75,
            source_name="invoices.csv",
            external_translation_enabled=False,
        )

        # Input list remains strictly immutable
        self.assertEqual(original_data, snapshot)

        # Verify Duplicate Records Report CSV round-trip
        dups_parsed = pd.read_csv(io.BytesIO(dataframe_to_csv_bytes(df_dups)))
        self.assertEqual(len(dups_parsed), 1)
        self.assertEqual(int(dups_parsed.iloc[0]["Duplicate_Group"]), 1)
        self.assertEqual(int(dups_parsed.iloc[0]["Record_A_Number"]), 2)
        self.assertEqual(int(dups_parsed.iloc[0]["Record_B_Number"]), 4)
        self.assertEqual(dups_parsed.iloc[0]["Record_A_Text"], "Invoice #101 for Acme Corp")
        self.assertEqual(dups_parsed.iloc[0]["Source"], "invoices.csv")

        # Verify Potential Matches Report marks Auto_Grouped = No
        cand_parsed = pd.read_csv(io.BytesIO(dataframe_to_csv_bytes(df_cand)))
        self.assertEqual(len(cand_parsed), 1)
        self.assertEqual(cand_parsed.iloc[0]["Auto_Grouped"], "No")
        self.assertEqual(int(cand_parsed.iloc[0]["Record_A_Number"]), 5)
        self.assertEqual(int(cand_parsed.iloc[0]["Record_B_Number"]), 7)
        self.assertAlmostEqual(float(cand_parsed.iloc[0]["Cutoff_Threshold"]), 0.75, places=2)

        # Verify Critical Differences Report preserves conflict details
        crit_parsed = pd.read_csv(io.BytesIO(dataframe_to_csv_bytes(df_crit)))
        self.assertEqual(len(crit_parsed), 1)
        self.assertEqual(crit_parsed.iloc[0]["Auto_Grouped"], "No")
        self.assertIn("numeric_difference: 1200 != 2500", crit_parsed.iloc[0]["Detected_Conflicts"])

        # Verify Summary Report records policy note
        summary_parsed = pd.read_csv(io.BytesIO(dataframe_to_csv_bytes(df_summary)))
        metrics_map = dict(zip(summary_parsed["Metric"], summary_parsed["Value"]))
        self.assertEqual(str(metrics_map["Total Records Analyzed"]), "6")
        self.assertEqual(str(metrics_map["Confirmed Duplicate Pairs"]), "1")
        self.assertIn("no records merged", metrics_map["Data Integrity Policy"])

    def test_empty_reports_return_valid_header_only_csv(self):
        df_dups = build_duplicate_records_report(["Single item"], [], [], [[1.0]])
        df_cand = build_potential_matches_report(["Single item"], [], 0.75)
        df_crit = build_critical_differences_report(["Single item"], [])
        for df in (df_dups, df_cand, df_crit):
            self.assertEqual(len(df), 0)
            csv_bytes = dataframe_to_csv_bytes(df)
            parsed = pd.read_csv(io.BytesIO(csv_bytes))
            self.assertEqual(list(parsed.columns), list(df.columns))


class TestT19NavigationAndWorkflow(unittest.TestCase):
    """End-to-end AppTest covering T-19.2 top navigation, central workspace, results, and exports."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_first_screen_all_nav_pages_results_and_downloads(self):
        # Craft deterministic embeddings covering confirmed match, candidate review, and critical conflict
        v_dup = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        v_cand_a = np.array([0.0, 1.0, 0.0, 0.0], dtype=float)
        v_cand_b = np.array([0.0, 0.72, np.sqrt(1 - 0.72**2), 0.0], dtype=float)
        v_conf_a = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        v_conf_b = np.array([0.0, 0.0, np.sqrt(1 - 0.91**2), 0.91], dtype=float)
        embeddings = np.vstack([v_dup, v_dup, v_cand_a, v_cand_b, v_conf_a, v_conf_b])

        class FakeModel:
            def encode(self, texts):
                return embeddings

        records_text = "\n".join(
            [
                "Quarterly budget report",
                "Quarterly budget report",
                "Customer onboarding started",
                "Client account activation initiated",
                "Invoice total USD 100",
                "Invoice total USD 500",
            ]
        )

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()

            # 1) First screen matches T-21A heading, subtitle, zero sidebar, and 3 input choices
            first_md = "\n".join(m.value for m in at.markdown)
            self.assertIn("Find duplicate and similar records. Keep control of your data.", first_md)
            self.assertIn(
                "Upload your files, review duplicate suggestions and conflicting information, then download your cleaned data.",
                first_md,
            )
            self.assertEqual(len(at.sidebar.button), 0)
            self.assertEqual(len(at.tabs), 0)
            self.assertEqual(
                list(at.radio[0].options),
                ["CSV Spreadsheet", "PDF Document", "Manual Text"],
            )
            # Inline advanced settings available right on first screen
            self.assertEqual(len(at.slider), 1)
            self.assertAlmostEqual(at.slider[0].value, 0.75)
            self.assertEqual(len(at.checkbox), 1)
            self.assertFalse(at.checkbox[0].value)

            # PDF input mode explains scanned PDF limitations clearly
            at.radio[0].set_value("PDF Document")
            at.run()
            pdf_md = "\n".join(m.value for m in at.markdown)
            self.assertIn("Scanned or image-only PDFs", pdf_md)

            # Top navigation & Advanced Options pages render without error pre-analysis
            for nav_label in (
                "How It Works",
                "Help",
                "Advanced Analysis",
                "Similarity Network Graph",
                "Cosine Similarity Matrix",
                "Advanced Settings",
                "About DupDetector AI",
            ):
                next(b for b in at.button if b.label == nav_label).click()
                at.run()
                self.assertEqual(list(at.exception), [])

            # Navigate back via top-left brand home button, switch to Manual Text, and run analysis
            next(b for b in at.button if b.label == "DupDetector AI").click()
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            manual_md = "\n".join(m.value for m in at.markdown)
            self.assertIn("record(s) ready", manual_md)
            at.text_area[0].set_value(records_text)
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertEqual(at.session_state["active_page"], "Analysis Results")
            self.assertEqual(len(at.tabs), 4)

            results_md = "\n".join(m.value for m in at.markdown)
            self.assertIn("Records Analyzed", results_md)
            self.assertIn("Confirmed Duplicate Pairs", results_md)
            self.assertIn("Potential Matches", results_md)
            self.assertIn("Critical Differences", results_md)
            self.assertIn("CONFIRMED DUPLICATE (1.00)", results_md)
            self.assertIn("CANDIDATE REVIEW (0.72)", results_md)
            self.assertIn("CRITICAL DIFFERENCE", results_md)

            # Next action buttons on Results screen
            button_labels = [b.label for b in at.button]
            self.assertIn("Review Results", button_labels)
            self.assertIn("Download Reports", button_labels)

            # Cosine Matrix available cleanly in Tab 4
            self.assertEqual(at.dataframe[0].value.shape, (6, 6))

            # Click Download Reports CTA and verify all 4 reports render
            next(b for b in at.button if b.label == "Download Reports").click()
            at.run()
            self.assertEqual(list(at.exception), [])
            self.assertEqual(at.session_state["active_page"], "Downloads")
            dl_md = "\n".join(m.value for m in at.markdown)
            for label in (
                "Duplicate Records Report",
                "Potential Matches Report",
                "Critical Differences Report",
                "Analysis Summary",
            ):
                self.assertIn(label, dl_md)

            # Verify dedicated Advanced views render without error post-analysis
            for adv_page in (
                "Advanced Analysis",
                "Similarity Network Graph",
                "Cosine Similarity Matrix",
            ):
                next(b for b in at.button if b.label == adv_page).click()
                at.run()
                self.assertEqual(list(at.exception), [])

    def test_csv_and_pdf_upload_workflows_through_app_pipeline(self):
        import fitz

        doc = fitz.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "Invoice #101 Acme Corp\nInvoice #101 Acme Corp")
        p2 = doc.new_page()
        p2.insert_text((72, 72), "Database schema migration")
        pdf_bytes = doc.tobytes()
        pdf_records, page_count = parse_pdf_bytes_with_metadata(pdf_bytes)
        self.assertEqual(page_count, 2)
        self.assertEqual(len(pdf_records), 3)

        csv_bytes = (
            "record\n"
            "Quarterly budget report\n"
            "Quarterly budget report\n"
            "Unrelated legal filing\n"
        ).encode("utf-8")
        csv_records = parse_csv_bytes(csv_bytes)
        self.assertEqual(len(csv_records), 3)

        class FakeUpload:
            def __init__(self, name, payload):
                self.name = name
                self._payload = payload
                self.size = len(payload)

            def getvalue(self):
                return self._payload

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

        csv_upload = FakeUpload("sample_records.csv", csv_bytes)
        pdf_upload = FakeUpload("contracts.pdf", pdf_bytes)

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            # CSV end-to-end execution via mocked file_uploader
            with patch("streamlit.file_uploader", return_value=csv_upload):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                csv_md = "\n".join(m.value for m in at.markdown)
                self.assertIn("sample_records.csv", csv_md)
                self.assertIn("Valid UTF-8 CSV", csv_md)
                self.assertIn("3 record(s) ready", csv_md)
                # Ensure _queue_find_duplicates sees the uploaded file
                at.session_state["_w_csv_file"] = csv_upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()
                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.session_state["active_page"], "Analysis Results")
                self.assertEqual(at.session_state["input_source_name"], "sample_records.csv")

            # PDF end-to-end execution via mocked file_uploader
            with patch("streamlit.file_uploader", return_value=pdf_upload):
                at_pdf = AppTest.from_file(APP_PATH, default_timeout=30)
                at_pdf.run()
                at_pdf.radio[0].set_value("PDF Document")
                at_pdf.run()
                pdf_md = "\n".join(m.value for m in at_pdf.markdown)
                self.assertIn("contracts.pdf", pdf_md)
                self.assertIn("2 page(s)", pdf_md)
                self.assertIn("3 record(s)", pdf_md)
                at_pdf.session_state["_w_pdf_file"] = pdf_upload
                next(b for b in at_pdf.button if b.label == "Find Duplicates").click()
                at_pdf.run()
                self.assertEqual(list(at_pdf.exception), [])
                self.assertEqual(at_pdf.session_state["active_page"], "Analysis Results")
                self.assertEqual(at_pdf.session_state["input_source_name"], "contracts.pdf")

    def test_invalid_csv_and_pdf_rejected_safely(self):
        with self.assertRaises(UploadValidationError):
            parse_csv_bytes(b"")
        with self.assertRaises(UploadValidationError):
            parse_pdf_bytes(b"not a pdf")


if __name__ == "__main__":
    unittest.main()
