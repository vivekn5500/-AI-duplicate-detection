"""Focused tests for T-21C Download Experience & Export Guidance."""

import csv
import io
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

from export_utils import generate_validated_csv_export_bundle
from pipeline_utils import (
    compute_connected_clusters,
    extract_conflict_review_pairs,
    extract_semantic_candidate_review_pairs,
    extract_threshold_pairs,
)
from review_utils import ReconciliationError, build_csv_review_plan


class _FakeUpload:
    def __init__(self, name, payload):
        self.name = name
        self._payload = payload
        self.size = len(payload)

    def getvalue(self):
        return self._payload


def _capture_downloads():
    """Wrap st.download_button to inspect exact file_name, type, label, key, and bytes."""
    records = []
    orig_download_button = st.download_button

    def wrapped_download_button(*args, **kwargs):
        label = kwargs.get("label", args[0] if args else "")
        data = kwargs.get("data", args[1] if len(args) > 1 else b"")
        file_name = kwargs.get("file_name", args[2] if len(args) > 2 else "")
        key = kwargs.get("key", "")
        btn_type = kwargs.get("type", "secondary")
        records.append(
            {
                "label": label,
                "data": data,
                "file_name": file_name,
                "key": key,
                "type": btn_type,
            }
        )
        return orig_download_button(*args, **kwargs)

    return records, wrapped_download_button


class TestT21CDownloadExperience(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(PROJECT_DIR)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def _build_csv_fixture(self):
        csv_payload = (
            "Record_Text,Department,Amount\n"
            "Quarterly cloud hosting invoice,IT,1200\n"
            "Quarterly cloud hosting invoice,Finance,1200\n"
            "Customer onboarding started,Ops,0\n"
            "Client account activation initiated,Ops,0\n"
            "Annual license fee USD 100,Legal,100\n"
            "Annual license fee USD 500,Legal,500\n"
            "Database schema migration completed,Infra,0\n"
        ).encode("utf-8")
        v_dup = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_pot_a = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_pot_b = np.array([0.0, 0.72, np.sqrt(1 - 0.72**2), 0.0, 0.0, 0.0], dtype=float)
        v_crit_a = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=float)
        v_crit_b = np.array([0.0, 0.0, 0.0, 0.92, np.sqrt(1 - 0.92**2), 0.0], dtype=float)
        v_uniq = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=float)
        embeddings = np.vstack([v_dup, v_dup, v_pot_a, v_pot_b, v_crit_a, v_crit_b, v_uniq])
        return _FakeUpload("t21c_downloads.csv", csv_payload), embeddings

    def test_downloads_hierarchy_filenames_descriptions_and_contents_with_unresolved_and_resolved(self):
        csv_upload, embeddings = self._build_csv_fixture()
        captured, wrapped_dl = _capture_downloads()

        class FakeModel:
            def encode(self, texts):
                return embeddings

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            with patch("streamlit.file_uploader", return_value=csv_upload):
                with patch("streamlit.download_button", side_effect=wrapped_dl):
                    at = AppTest.from_file(APP_PATH, default_timeout=30)
                    at.run()
                    at.session_state["_w_csv_file"] = csv_upload
                    captured.clear()
                    next(b for b in at.button if b.label == "Find Duplicates").click()
                    at.run()

                    self.assertEqual(list(at.exception), [])
                    self.assertEqual(at.session_state["active_page"], "Analysis Results")
                    # Five-tab navigation preserved
                    self.assertEqual(len(at.tabs), 5)
                    self.assertEqual(at.tabs[4].label, "Downloads (8)")

                    # Reconciliation passes even with unresolved items -> all 8 downloads available
                    self.assertEqual(len(at.get("download_button")), 8)
                    self.assertEqual(len(captured), 8)

                    expected_order = [
                        "dupdetector_cleaned_dataset.csv",
                        "dupdetector_excluded_records.csv",
                        "dupdetector_confirmed_duplicate_groups.csv",
                        "dupdetector_unique_records.csv",
                        "dupdetector_potential_matches.csv",
                        "dupdetector_critical_differences.csv",
                        "dupdetector_review_decision_audit.csv",
                        "dupdetector_analysis_summary.csv",
                    ]
                    self.assertEqual([r["file_name"] for r in captured], expected_order)

                    # Cleaned dataset is the sole primary download; all 7 others use consistent secondary styling
                    self.assertEqual(captured[0]["type"], "primary")
                    self.assertTrue(all(r["type"] == "secondary" for r in captured[1:]))

                    md = "\n".join(m.value for m in at.markdown)
                    # Clear hierarchy headings in order
                    idx_a = md.index("Final Dataset")
                    idx_b = md.index("Excluded Records")
                    idx_c = md.index("Review Reports")
                    idx_d = md.index("Audit &amp; Summary")
                    self.assertTrue(idx_a < idx_b < idx_c < idx_d)

                    # Required user guidance and accurate descriptions
                    self.assertIn("Primary Output", md)
                    self.assertIn(
                        "This is your cleaned dataset. Records selected for retention are included. "
                        "Unresolved records remain included by default.",
                        md,
                    )
                    self.assertIn("Excluded records are not permanently deleted.", md)
                    self.assertIn("exclusion reasons", md)
                    self.assertIn("retained record references", md)
                    self.assertIn("similarity scores", md)
                    self.assertIn("never auto-grouped", md)
                    self.assertIn("blocked from grouping due to conflicting details", md)
                    self.assertIn("RETAINED or EXCLUDED", md)
                    self.assertIn("reconciliation verification status", md)

                    # Verify CSV contents match export_utils bundle byte-for-byte with unresolved defaults
                    csv_dataset = at.session_state["csv_dataset"]
                    raw_sim = at.session_state["similarity_matrix"]
                    hyb_sim = at.session_state["hybrid_matrix"]
                    sim = hyb_sim if hyb_sim is not None else raw_sim
                    pair_analyses = at.session_state["pair_analyses"] or {}
                    threshold = float(at.session_state["threshold"])
                    record_count = len(at.session_state["cleaned_data"])
                    groups = compute_connected_clusters(sim, threshold, record_count=record_count)
                    detailed_pairs = extract_threshold_pairs(sim, threshold, record_count=record_count)
                    blocked_pairs = extract_conflict_review_pairs(
                        raw_sim, sim, pair_analyses, threshold, record_count=record_count
                    )
                    candidate_pairs = extract_semantic_candidate_review_pairs(
                        raw_sim, sim, pair_analyses, threshold, record_count=record_count
                    )
                    plan = build_csv_review_plan(
                        csv_dataset=csv_dataset,
                        record_indices=at.session_state["record_indices"],
                        groups=groups,
                        raw_similarity_matrix=raw_sim,
                        similarity_matrix=sim,
                        pair_analyses=pair_analyses,
                        candidate_review_pairs=candidate_pairs,
                        blocked_review_pairs=blocked_pairs,
                        item_keywords=at.session_state["keywords"] or {},
                    )
                    expected_bundle = generate_validated_csv_export_bundle(
                        csv_dataset=csv_dataset,
                        review_plan=plan,
                        decisions_state=at.session_state["csv_review_decisions"],
                        total_matches=len(detailed_pairs),
                        threshold=threshold,
                        source_name=at.session_state["input_source_name"],
                        external_translation_enabled=False,
                    )
                    by_name = {r["file_name"]: r["data"] for r in captured}
                    self.assertEqual(by_name["dupdetector_cleaned_dataset.csv"], expected_bundle.cleaned_csv_bytes)
                    self.assertEqual(by_name["dupdetector_excluded_records.csv"], expected_bundle.excluded_csv_bytes)
                    self.assertEqual(by_name["dupdetector_confirmed_duplicate_groups.csv"], expected_bundle.confirmed_groups_bytes)
                    self.assertEqual(by_name["dupdetector_unique_records.csv"], expected_bundle.unique_records_bytes)
                    self.assertEqual(by_name["dupdetector_potential_matches.csv"], expected_bundle.potential_matches_bytes)
                    self.assertEqual(by_name["dupdetector_critical_differences.csv"], expected_bundle.critical_differences_bytes)
                    self.assertEqual(by_name["dupdetector_review_decision_audit.csv"], expected_bundle.audit_bytes)
                    self.assertEqual(by_name["dupdetector_analysis_summary.csv"], expected_bundle.summary_bytes)

                    # Make an explicit exclusion decision: keep Record #1 -> Record #2 excluded
                    captured.clear()
                    next(b for b in at.button if b.label == "Keep this record (#1)").click()
                    at.run()
                    self.assertEqual(list(at.exception), [])
                    by_name_after = {r["file_name"]: r["data"] for r in captured}
                    cleaned_rows = list(
                        csv.reader(io.StringIO(by_name_after["dupdetector_cleaned_dataset.csv"].decode("utf-8-sig")))
                    )
                    excluded_rows = list(
                        csv.reader(io.StringIO(by_name_after["dupdetector_excluded_records.csv"].decode("utf-8-sig")))
                    )
                    self.assertEqual(len(cleaned_rows) - 1, 6)
                    self.assertEqual(len(excluded_rows) - 1, 1)
                    self.assertEqual(excluded_rows[1][0], "2")

                    # Dedicated Downloads page shows the same 8 downloads and primary hierarchy
                    captured.clear()
                    next(b for b in at.button if b.label == "Download Reports").click()
                    at.run()
                    self.assertEqual(list(at.exception), [])
                    self.assertEqual(at.session_state["active_page"], "Downloads")
                    self.assertEqual([r["file_name"] for r in captured], expected_order)
                    self.assertEqual(captured[0]["type"], "primary")

    def test_reconciliation_failure_blocks_all_downloads_everywhere(self):
        csv_upload, embeddings = self._build_csv_fixture()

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
                self.assertEqual(len(at.get("download_button")), 8)

                with patch(
                    "export_utils.reconcile_csv_decisions",
                    side_effect=ReconciliationError("Simulated reconciliation mismatch"),
                ):
                    at.run()
                    self.assertEqual(list(at.exception), [])
                    self.assertEqual(len(at.get("download_button")), 0)
                    self.assertTrue(any("Export blocked" in e.value for e in at.error))

                    next(b for b in at.button if b.label == "Download Reports").click()
                    at.run()
                    self.assertEqual(list(at.exception), [])
                    self.assertEqual(at.session_state["active_page"], "Downloads")
                    self.assertEqual(len(at.get("download_button")), 0)
                    self.assertTrue(any("Export blocked" in e.value for e in at.error))

    def test_manual_and_pdf_download_workflows_remain_unaffected(self):
        embeddings = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=float)
        captured, wrapped_dl = _capture_downloads()

        class FakeModel:
            def encode(self, texts):
                return embeddings

        # Manual Text workflow
        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            with patch("streamlit.download_button", side_effect=wrapped_dl):
                at_m = AppTest.from_file(APP_PATH, default_timeout=30)
                at_m.run()
                at_m.radio[0].set_value("Manual Text")
                at_m.run()
                at_m.text_area[0].set_value("Record one\nRecord one\nDistinct entry")
                at_m.run()
                next(b for b in at_m.button if b.label == "Find Duplicates").click()
                at_m.run()
                self.assertEqual(list(at_m.exception), [])
                self.assertEqual(len(at_m.tabs), 4)

                captured.clear()
                next(b for b in at_m.button if b.label == "Download Reports").click()
                at_m.run()
                self.assertEqual(list(at_m.exception), [])
                self.assertEqual(
                    [r["file_name"] for r in captured],
                    [
                        "dupdetector_duplicate_records.csv",
                        "dupdetector_potential_matches.csv",
                        "dupdetector_critical_differences.csv",
                        "dupdetector_analysis_summary.csv",
                    ],
                )

        # PDF Document workflow
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "PDF alpha\nPDF alpha\nPDF beta")
        pdf_upload = _FakeUpload("t21c_pdf.pdf", doc.tobytes())

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            with patch("streamlit.file_uploader", return_value=pdf_upload):
                with patch("streamlit.download_button", side_effect=wrapped_dl):
                    at_p = AppTest.from_file(APP_PATH, default_timeout=30)
                    at_p.run()
                    at_p.radio[0].set_value("PDF Document")
                    at_p.run()
                    at_p.session_state["_w_pdf_file"] = pdf_upload
                    next(b for b in at_p.button if b.label == "Find Duplicates").click()
                    at_p.run()
                    self.assertEqual(list(at_p.exception), [])
                    self.assertEqual(len(at_p.tabs), 4)

                    captured.clear()
                    next(b for b in at_p.button if b.label == "Download Reports").click()
                    at_p.run()
                    self.assertEqual(list(at_p.exception), [])
                    self.assertEqual(
                        [r["file_name"] for r in captured],
                        [
                            "dupdetector_duplicate_records.csv",
                            "dupdetector_potential_matches.csv",
                            "dupdetector_critical_differences.csv",
                            "dupdetector_analysis_summary.csv",
                        ],
                    )


if __name__ == "__main__":
    unittest.main()
