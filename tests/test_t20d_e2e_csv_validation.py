"""T-20D End-to-End CSV Workflow Validation across realistic datasets and edge cases."""

import csv
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_utils import DEFAULT_MODEL_NAME, ModelLoadError, load_sentence_transformer
from pipeline_utils import compute_connected_clusters, extract_conflict_review_pairs
from review_utils import (
    CRITICAL_DECISION_KEEP_A,
    DISPOSITION_EXCLUDED,
    DISPOSITION_RETAINED,
    GROUP_ACTION_KEEP_ALL,
    GROUP_ACTION_KEEP_MULTIPLE,
    GROUP_ACTION_KEEP_ONE,
    GROUP_ACTION_NOT_DUPLICATES,
    POTENTIAL_DECISION_CONFIRM,
    POTENTIAL_DECISION_REJECT,
    build_csv_review_plan,
    create_empty_review_decisions,
    reconcile_csv_decisions,
    set_confirmed_group_decision,
    set_critical_difference_decision,
    set_potential_match_decision,
)
from text_utils import clean_text
from upload_utils import parse_csv_bytes_with_dataset

APP_PATH = str(REPO_ROOT / "app.py")


class _TempCsvUpload:
    """UploadedFile stand-in backed by a real temporary CSV file on disk."""

    def __init__(self, file_path: Path):
        self.name = file_path.name
        self._payload = file_path.read_bytes()
        self.size = len(self._payload)

    def getvalue(self):
        return self._payload


def _capture_download_buttons():
    """Wrap streamlit.download_button to capture exact generated CSV bytes without altering UI behavior."""
    captured = {}
    orig_download_button = st.download_button

    def wrapped_download_button(*args, **kwargs):
        label = kwargs.get("label", args[0] if args else "")
        data = kwargs.get("data", args[1] if len(args) > 1 else b"")
        file_name = kwargs.get("file_name", args[2] if len(args) > 2 else "")
        key = kwargs.get("key", "")
        if str(key).startswith("results_dl_"):
            captured[file_name] = data
        return orig_download_button(*args, **kwargs)

    return captured, wrapped_download_button


def _write_and_reopen_csv(temp_dir: Path, filename: str, raw_bytes: bytes):
    """Write downloaded CSV bytes to disk, reopen them, and parse back with csv.reader."""
    out_path = temp_dir / filename
    out_path.write_bytes(raw_bytes)
    reopened_bytes = out_path.read_bytes()
    text = reopened_bytes.decode("utf-8-sig")
    return list(csv.reader(io.StringIO(text)))


def _assert_reconciliation_and_original_preservation(test_case, original_dataset, cleaned_rows, excluded_rows, audit_rows, summary_rows):
    """Assert mandatory Section 5/6 invariants on actual reopened CSV report files."""
    orig_total = original_dataset.total_rows
    # Cleaned CSV headers and retained row count
    test_case.assertEqual(tuple(cleaned_rows[0]), original_dataset.headers)
    retained_count = len(cleaned_rows) - 1
    excluded_count = len(excluded_rows) - 1
    test_case.assertEqual(orig_total, retained_count + excluded_count)

    # Audit report covers every original record 1..N exactly once
    audit_header = audit_rows[0]
    disp_col = audit_header.index("Final_Disposition")
    rec_col = audit_header.index("Original_Record_Number")
    audit_records = [int(r[rec_col]) for r in audit_rows[1:]]
    test_case.assertEqual(audit_records, list(range(1, orig_total + 1)))

    audit_retained = [int(r[rec_col]) for r in audit_rows[1:] if r[disp_col] == DISPOSITION_RETAINED]
    audit_excluded = [int(r[rec_col]) for r in audit_rows[1:] if r[disp_col] == DISPOSITION_EXCLUDED]
    test_case.assertEqual(len(audit_retained), retained_count)
    test_case.assertEqual(len(audit_excluded), excluded_count)
    test_case.assertEqual(set(audit_retained) & set(audit_excluded), set())
    test_case.assertEqual(set(audit_retained) | set(audit_excluded), set(range(1, orig_total + 1)))

    # Excluded CSV record numbers match audit excluded set, have non-empty reasons, and preserve all original cells
    excl_rec_col = excluded_rows[0].index("Original_Record_Number")
    excl_reason_col = excluded_rows[0].index("Exclusion_Reason")
    excl_type_col = excluded_rows[0].index("Decision_Type")
    test_case.assertEqual(
        [int(r[excl_rec_col]) for r in excluded_rows[1:]],
        audit_excluded,
    )
    for r in excluded_rows[1:]:
        test_case.assertTrue(r[excl_reason_col].strip())
        test_case.assertTrue(r[excl_type_col].strip())
        orig_row = original_dataset.row_for_row_index(int(r[excl_rec_col]) - 1)
        test_case.assertEqual(tuple(r[4:]), orig_row.cells)

    # Cleaned CSV rows match retained original rows verbatim in original row order
    expected_retained_cells = [
        list(original_dataset.row_for_row_index(rec_num - 1).cells)
        for rec_num in audit_retained
    ]
    test_case.assertEqual(cleaned_rows[1:], expected_retained_cells)

    # Summary CSV agrees with actual counts and reconciliation status
    summary_map = {r[0]: r[1] for r in summary_rows[1:]}
    test_case.assertEqual(summary_map["Original CSV Records"], str(orig_total))
    test_case.assertEqual(summary_map["Retained Records"], str(retained_count))
    test_case.assertEqual(summary_map["Excluded Records"], str(excluded_count))
    test_case.assertIn("Verified", summary_map["Reconciliation Status"])


class TestT20DEndToEndCsvWorkflows(unittest.TestCase):
    """End-to-end validation using real cached model and realistic CSV datasets."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.real_model = load_sentence_transformer(
                DEFAULT_MODEL_NAME,
                model_cls=lambda name, local_files_only=False: __import__(
                    "sentence_transformers"
                ).SentenceTransformer(name, local_files_only=True),
            )
        except ModelLoadError:
            cls.real_model = None

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_dataset_a_ordinary_business_records_e2e_with_real_model(self):
        if self.real_model is None:
            self.skipTest(f"{DEFAULT_MODEL_NAME} is not cached locally.")

        csv_content = (
            "Record_Text,Account_ID,Department,Amount,Status\n"
            "Quarterly cloud hosting invoice for Acme Corp.,ACC-01,IT,1200,Pending\n"
            "  Quarterly cloud hosting invoice for Acme Corp!  ,ACC-02,Finance,1200,Approved\n"
            "Quarterly cloud hosting invoice for Acme Corp.,ACC-03,Ops,1200,Duplicate\n"
            "The weather is very sunny and warm today.,ENV-01,Ops,0,Log1\n"
            '"It is extremely bright, sunny, and warm outside.",ENV-02,Ops,0,Log2\n'
            "Annual software license fee is USD 12000.,LIC-01,Legal,12000,Active\n"
            "Annual software license fee is USD 18500.,LIC-02,Legal,18500,Active\n"
            "Contract renewal deadline is March 15 2026.,CTR-01,Sales,500,Open\n"
            "Contract renewal deadline is April 30 2026.,CTR-02,Sales,500,Open\n"
            "Payment for invoice 771 was approved.,PAY-01,Finance,771,Yes\n"
            "Payment for invoice 771 was not approved.,PAY-02,Finance,771,No\n"
            "PostgreSQL database vacuum and index maintenance completed.,DBA-01,Infra,0,Unique\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "business_records.csv"
            csv_path.write_bytes(csv_content.encode("utf-8"))
            original_dataset = parse_csv_bytes_with_dataset(csv_path.read_bytes())
            snapshot_rows = [(r.row_index, r.record_number, r.cells) for r in original_dataset.rows]

            upload = _TempCsvUpload(csv_path)
            captured, wrapped_dl = _capture_download_buttons()

            with patch("model_utils.SentenceTransformer", return_value=self.real_model), patch(
                "streamlit.file_uploader", return_value=upload
            ), patch("streamlit.download_button", side_effect=wrapped_dl):
                at = AppTest.from_file(APP_PATH, default_timeout=60)
                at.run()

                # 1-2) Upload preview & record count
                upload_md = "\n".join(m.value for m in at.markdown)
                self.assertIn("business_records.csv", upload_md)
                self.assertIn("Valid UTF-8 CSV", upload_md)
                self.assertIn("12 record(s) ready", upload_md)
                self.assertAlmostEqual(at.session_state["threshold"], 0.75)

                # 3) Run duplicate detection
                at.session_state["_w_csv_file"] = upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()
                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.session_state["active_page"], "Analysis Results")

                results_md = "\n".join(m.value for m in at.markdown)
                self.assertIn("Duplicate Group #1 (3 records)", results_md)
                self.assertIn("PostgreSQL database vacuum", results_md)
                self.assertIn("Critical Difference #", results_md)
                self.assertIn("Original (12) = Retained (12) + Excluded (0)", results_md)

                # 8-9) Make explicit review decisions AND leave some unresolved:
                # Group 1 (rows 0, 1, 2): Keep multiple (rows 0 and 2), exclude row 1 (Record #2)
                grp1_radio = next(r for r in at.radio if r.label == "Decision for Duplicate Group #1")
                grp1_radio.set_value(GROUP_ACTION_KEEP_MULTIPLE)
                at.run()
                next(c for c in at.checkbox if c.label == "Keep Record #1").set_value(True)
                next(c for c in at.checkbox if c.label == "Keep Record #3").set_value(True)
                at.run()

                # Group 2 (rows 3, 4): Leave unresolved!
                # Critical Difference #1: explicitly choose Keep Record #A only
                crit1_radio = next(
                    r for r in at.radio if r.label == "Explicit decision for Critical Difference #1"
                )
                crit1_radio.set_value(CRITICAL_DECISION_KEEP_A)
                at.run()

                # Critical Difference #2+: remain unresolved!
                self.assertEqual(list(at.exception), [])
                updated_md = "\n".join(m.value for m in at.markdown)
                # 1 excluded from Group 1 + 1 excluded from Critical Difference #1 = 2 excluded, 10 retained
                self.assertIn("Original (12) = Retained (10) + Excluded (2)", updated_md)

                # 10-12) Reopen all 8 actual downloaded CSV reports from disk and inspect contents
                expected_files = {
                    "dupdetector_cleaned_dataset.csv",
                    "dupdetector_excluded_records.csv",
                    "dupdetector_confirmed_duplicate_groups.csv",
                    "dupdetector_unique_records.csv",
                    "dupdetector_potential_matches.csv",
                    "dupdetector_critical_differences.csv",
                    "dupdetector_review_decision_audit.csv",
                    "dupdetector_analysis_summary.csv",
                }
                self.assertEqual(set(captured.keys()), expected_files)

                out_dir = tmp_dir / "exports"
                out_dir.mkdir()
                parsed_reports = {
                    fname: _write_and_reopen_csv(out_dir, fname, payload)
                    for fname, payload in captured.items()
                }

                _assert_reconciliation_and_original_preservation(
                    self,
                    original_dataset,
                    parsed_reports["dupdetector_cleaned_dataset.csv"],
                    parsed_reports["dupdetector_excluded_records.csv"],
                    parsed_reports["dupdetector_review_decision_audit.csv"],
                    parsed_reports["dupdetector_analysis_summary.csv"],
                )

                # Verify unresolved group 2 retained both records
                groups_rows = parsed_reports["dupdetector_confirmed_duplicate_groups.csv"]
                self.assertGreaterEqual(len(groups_rows), 3)
                self.assertEqual(groups_rows[1][3], "Resolved")
                self.assertEqual(groups_rows[2][3], "Unresolved (Retained by Default)")
                self.assertEqual(groups_rows[2][6], "")  # 0 excluded from unresolved group 2

                # Original uploaded dataset remained untouched
                self.assertEqual(
                    [(r.row_index, r.record_number, r.cells) for r in at.session_state["csv_dataset"].rows],
                    snapshot_rows,
                )

    def test_dataset_b_multilingual_hindi_marathi_mixed_e2e_with_real_model(self):
        if self.real_model is None:
            self.skipTest(f"{DEFAULT_MODEL_NAME} is not cached locally.")

        csv_content = (
            "\ufeffसंदेश,भाषा,शहर,टिप्पणी\n"
            "आज मौसम बहुत सुहावना है।,Hindi,दिल्ली,दर्\u200dया\n"
            "आज मौसम बहुत सुहावना है।,Hindi,पुणे,Copy 2\n"
            "आज हवामान खूप छान आहे!,Marathi,मुंबई,पहिला\n"
            "  आज हवामान खूप छान आहे  ,Marathi,ठाणे,दुसरा\n"
            "Order #12 está retrasado — café 2026,Mixed,Madrid,USD 100\n"
            "Order #12 está retrasado — café 2027,Mixed,Madrid,USD 100\n"
            "नवीन प्रकल्प अहवाल तयार आहे.,Marathi,नागपूर,Unique\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "multilingual_records.csv"
            csv_path.write_bytes(csv_content.encode("utf-8"))
            original_dataset = parse_csv_bytes_with_dataset(csv_path.read_bytes())
            upload = _TempCsvUpload(csv_path)
            captured, wrapped_dl = _capture_download_buttons()

            with patch("model_utils.SentenceTransformer", return_value=self.real_model), patch(
                "streamlit.file_uploader", return_value=upload
            ), patch("streamlit.download_button", side_effect=wrapped_dl):
                at = AppTest.from_file(APP_PATH, default_timeout=60)
                at.run()
                at.session_state["_w_csv_file"] = upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()

                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.session_state["active_page"], "Analysis Results")

                # Keep Record #1 in Group 1 (Hindi pair), leave remaining groups/conflicts as-is or resolve
                next(b for b in at.button if b.label == "Keep this record (#1)").click()
                at.run()
                self.assertEqual(list(at.exception), [])

                out_dir = tmp_dir / "exports_b"
                out_dir.mkdir()
                parsed_reports = {
                    fname: _write_and_reopen_csv(out_dir, fname, payload)
                    for fname, payload in captured.items()
                }
                _assert_reconciliation_and_original_preservation(
                    self,
                    original_dataset,
                    parsed_reports["dupdetector_cleaned_dataset.csv"],
                    parsed_reports["dupdetector_excluded_records.csv"],
                    parsed_reports["dupdetector_review_decision_audit.csv"],
                    parsed_reports["dupdetector_analysis_summary.csv"],
                )
                cleaned_flat = "\n".join(",".join(r) for r in parsed_reports["dupdetector_cleaned_dataset.csv"])
                self.assertIn("दर्\u200dया", cleaned_flat)
                self.assertIn("नवीन प्रकल्प अहवाल तयार आहे.", cleaned_flat)

    def test_dataset_c_data_integrity_edge_cases_e2e_and_all_8_reports(self):
        # Covers: empty cells, empty col1, duplicate headers, empty header, commas/quotes/newlines in cells,
        # leading zeros, numeric IDs, NA/null strings, special chars, shorter & wider ragged rows
        csv_content = (
            "Summary,,Owner,Amount,Summary\n"
            '"Alpha, ""Quoted""\nLine2",  ,00123,NA,"Special & < > ; | ₹ €"\n'
            ",BlankCol1,,00001,BlankRow\n"
            '"Alpha, ""Quoted""\nLine2",Sub2,00456,null,"DiffCols"\n'
            "Beta short row,Only2\n"
            "Gamma wide row,C2,00789,true,S5,ExtraWideCell\n"
            "---,PunctCol1,00999,None,Skipped\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "edge_cases.csv"
            csv_path.write_bytes(csv_content.encode("utf-8"))
            original_dataset = parse_csv_bytes_with_dataset(csv_path.read_bytes())

            # 4 matched surviving rows after clean_text (rows 0, 2, 3, 4; row 1 blank, row 5 '---')
            self.assertEqual(original_dataset.total_rows, 6)
            self.assertEqual(original_dataset.headers, ("Summary", "", "Owner", "Amount", "Summary", ""))
            self.assertEqual(original_dataset.rows[3].cells, ("Beta short row", "Only2", "", "", "", ""))
            self.assertEqual(original_dataset.rows[4].cells, ("Gamma wide row", "C2", "00789", "true", "S5", "ExtraWideCell"))

            embs = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            )

            class FakeModel:
                def encode(self, texts):
                    return embs

            upload = _TempCsvUpload(csv_path)
            captured, wrapped_dl = _capture_download_buttons()

            with patch("model_utils.SentenceTransformer", return_value=FakeModel()), patch(
                "streamlit.file_uploader", return_value=upload
            ), patch("streamlit.download_button", side_effect=wrapped_dl):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                at.session_state["_w_csv_file"] = upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()

                # Must NOT crash st.dataframe on duplicate ("Summary", "Summary") or empty ("", "") headers!
                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.session_state["active_page"], "Analysis Results")

                # Choose Keep Record #1 in Group 1 (rows 0 and 2 -> Record #1 and Record #3)
                next(b for b in at.button if b.label == "Keep this record (#1)").click()
                at.run()
                self.assertEqual(list(at.exception), [])

                out_dir = tmp_dir / "exports_c"
                out_dir.mkdir()
                parsed_reports = {
                    fname: _write_and_reopen_csv(out_dir, fname, payload)
                    for fname, payload in captured.items()
                }
                _assert_reconciliation_and_original_preservation(
                    self,
                    original_dataset,
                    parsed_reports["dupdetector_cleaned_dataset.csv"],
                    parsed_reports["dupdetector_excluded_records.csv"],
                    parsed_reports["dupdetector_review_decision_audit.csv"],
                    parsed_reports["dupdetector_analysis_summary.csv"],
                )
                # Leading zeros, multiline cell, quotes, empty cells, wide cell all survived round-trip
                cleaned = parsed_reports["dupdetector_cleaned_dataset.csv"]
                self.assertEqual(cleaned[1][0], 'Alpha, "Quoted"\nLine2')
                self.assertEqual(cleaned[1][2], "00123")
                self.assertEqual(cleaned[1][3], "NA")
                self.assertEqual(cleaned[1][4], "Special & < > ; | ₹ €")
                self.assertEqual(cleaned[4][5], "ExtraWideCell")

                # Unique records report preserves row 2 (blank col1), row 4 (Beta), row 5 (Gamma), row 6 (---)
                uniq = parsed_reports["dupdetector_unique_records.csv"]
                self.assertEqual([int(r[0]) for r in uniq[1:]], [2, 4, 5, 6])
                self.assertEqual(original_dataset.rows[0].cells[0], 'Alpha, "Quoted"\nLine2')

    def test_multiple_potential_matches_and_critical_differences_in_ui(self):
        # Regression test for late-binding format_func closures across multiple items
        csv_content = (
            "Text,Note\n"
            "Customer onboarding started for Northwind,P1a\n"
            "Client account activation initiated for Northwind,P1b\n"
            "Vendor registration opened for Contoso,P2a\n"
            "Supplier profile setup begun for Contoso,P2b\n"
            "Invoice fee is USD 100,C1a\n"
            "Invoice fee is USD 200,C1b\n"
            "Contract expires March 10 2026,C2a\n"
            "Contract expires April 25 2026,C2b\n"
        )
        embs = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.70, np.sqrt(1 - 0.70**2), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.68, np.sqrt(1 - 0.68**2), 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.93, np.sqrt(1 - 0.93**2), 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.94, np.sqrt(1 - 0.94**2)],
            ],
            dtype=float,
        )

        class FakeModel:
            def encode(self, texts):
                return embs

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "multi_review.csv"
            csv_path.write_bytes(csv_content.encode("utf-8"))
            original_dataset = parse_csv_bytes_with_dataset(csv_path.read_bytes())
            upload = _TempCsvUpload(csv_path)
            captured, wrapped_dl = _capture_download_buttons()

            with patch("model_utils.SentenceTransformer", return_value=FakeModel()), patch(
                "streamlit.file_uploader", return_value=upload
            ), patch("streamlit.download_button", side_effect=wrapped_dl):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                at.session_state["_w_csv_file"] = upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()
                self.assertEqual(list(at.exception), [])

                # Select actions on BOTH Potential Match #1 and #2 AND Critical Difference #1 and #2
                next(r for r in at.radio if r.label == "Decision for Potential Match #1").set_value(
                    POTENTIAL_DECISION_CONFIRM
                )
                at.run()
                next(r for r in at.radio if r.label == "Which record to keep for Potential Match #1").set_value(
                    "keep_a"
                )
                at.run()
                next(r for r in at.radio if r.label == "Decision for Potential Match #2").set_value(
                    POTENTIAL_DECISION_REJECT
                )
                at.run()
                next(r for r in at.radio if r.label == "Explicit decision for Critical Difference #1").set_value(
                    CRITICAL_DECISION_KEEP_A
                )
                at.run()
                next(r for r in at.radio if r.label == "Explicit decision for Critical Difference #2").set_value(
                    "keep_both"
                )
                at.run()
                self.assertEqual(list(at.exception), [])

                out_dir = Path(tmp) / "exports_multi"
                out_dir.mkdir()
                parsed_reports = {
                    fname: _write_and_reopen_csv(out_dir, fname, payload)
                    for fname, payload in captured.items()
                }
                _assert_reconciliation_and_original_preservation(
                    self,
                    original_dataset,
                    parsed_reports["dupdetector_cleaned_dataset.csv"],
                    parsed_reports["dupdetector_excluded_records.csv"],
                    parsed_reports["dupdetector_review_decision_audit.csv"],
                    parsed_reports["dupdetector_analysis_summary.csv"],
                )
                # Potential Match #1 kept #1 (excluded #2); Critical Difference #1 (0.94) kept #7 (excluded #8)
                excl = parsed_reports["dupdetector_excluded_records.csv"]
                self.assertEqual([int(r[0]) for r in excl[1:]], [2, 8])

    def test_wider_ragged_csv_and_display_column_uniqueness_regressions(self):
        from export_utils import _make_unique_display_columns
        from upload_utils import UploadValidationError

        # Collision-proof display columns for duplicate/empty/already-suffixed headers
        cols = _make_unique_display_columns(["", "Unnamed_Column", "A", "A (2)", "A"])
        self.assertEqual(len(cols), len(set(cols)))
        self.assertEqual(cols, ["Unnamed_Column", "Unnamed_Column (2)", "A", "A (2)", "A (3)"])

        # Wider ragged row later in file preserves extra cell without dropping/shifting
        ds = parse_csv_bytes_with_dataset(b"a,b\n1,2\n3,4,5\n")
        self.assertEqual(ds.headers, ("a", "b", ""))
        self.assertEqual([r.cells for r in ds.rows], [("1", "2", ""), ("3", "4", "5")])

        # Unclosed-quote malformed CSV is still strictly rejected
        with self.assertRaises(UploadValidationError):
            parse_csv_bytes_with_dataset(b'col1,col2\n"unclosed quote,value\nnext,row\n')

    def test_manual_and_pdf_regression_workflows_unchanged(self):
        embs = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float)

        class FakeModel:
            def encode(self, texts):
                return embs

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "PDF alpha\nPDF alpha")
        pdf_bytes = doc.tobytes()

        class FakePdf:
            name = "reg.pdf"
            size = len(pdf_bytes)

            def getvalue(self):
                return pdf_bytes

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            # Manual Text workflow uses legacy 4-tab Analysis Results (with Advanced Analysis)
            at_m = AppTest.from_file(APP_PATH, default_timeout=30)
            at_m.run()
            at_m.radio[0].set_value("Manual Text")
            at_m.run()
            at_m.text_area[0].set_value("Manual one\nManual one")
            next(b for b in at_m.button if b.label == "Find Duplicates").click()
            at_m.run()
            self.assertEqual(list(at_m.exception), [])
            self.assertIsNone(at_m.session_state["csv_dataset"])
            self.assertEqual(at_m.dataframe[0].value.shape, (2, 2))

            # PDF workflow
            with patch("streamlit.file_uploader", return_value=FakePdf()):
                at_p = AppTest.from_file(APP_PATH, default_timeout=30)
                at_p.run()
                at_p.radio[0].set_value("PDF Document")
                at_p.run()
                at_p.session_state["_w_pdf_file"] = FakePdf()
                next(b for b in at_p.button if b.label == "Find Duplicates").click()
                at_p.run()
                self.assertEqual(list(at_p.exception), [])
                self.assertIsNone(at_p.session_state["csv_dataset"])
                self.assertEqual(at_p.session_state["input_source_name"], "reg.pdf")


if __name__ == "__main__":
    unittest.main()
