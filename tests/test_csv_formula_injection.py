"""Regression tests for T-26B CSV formula-injection protection across all export paths."""

import csv
import io
import os
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(REPO_ROOT / "app.py")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from export_utils import (
    build_analysis_summary_report,
    build_critical_differences_report,
    build_duplicate_records_report,
    build_potential_matches_report,
    dataframe_to_csv_bytes,
    generate_validated_csv_export_bundle,
)
from pipeline_utils import (
    compute_connected_clusters,
    extract_conflict_review_pairs,
    extract_semantic_candidate_review_pairs,
    extract_threshold_pairs,
    run_analysis_pipeline,
)
from review_utils import (
    CRITICAL_DECISION_KEEP_A,
    build_csv_review_plan,
    create_empty_review_decisions,
    set_confirmed_group_decision,
    set_critical_difference_decision,
    GROUP_ACTION_KEEP_ONE,
)
from text_utils import clean_text
from upload_utils import parse_csv_bytes_with_dataset, sanitize_csv_cell


_NEGATIVE_DECIMAL_RE = re.compile(r"^-(?:\d+(?:\.\d+)?|\.\d+)$")
_HYPHEN_ONLY_RE = re.compile(r"^-{2,}$")


def _parse_csv_bytes(raw_bytes):
    return list(csv.reader(io.StringIO(raw_bytes.decode("utf-8-sig"))))


def _is_spreadsheet_safe_cell(cell_text):
    """Return True if a spreadsheet application will not interpret cell_text as a formula."""
    if not cell_text:
        return True
    if _NEGATIVE_DECIMAL_RE.fullmatch(cell_text) or _HYPHEN_ONLY_RE.fullmatch(cell_text):
        return True
    if cell_text[0] in ("\t", "\r"):
        return False
    stripped = cell_text.lstrip(" \t\r\n\v\f\x00\x01\x02\x03\x04\x05\x06\x07\x08\x0b\x0c\x0e\x0f\x10\x11\x12\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c\x1d\x1e\x1f\x7f\u00a0")
    if stripped and stripped[0] in ("=", "+", "-", "@"):
        return False
    return True


class TestSanitizeCsvCellUnit(unittest.TestCase):
    """Unit tests for sanitize_csv_cell covering triggers, control chars, numbers, and Unicode."""

    def test_direct_formula_prefixes_are_neutralized(self):
        payloads = [
            "=1+1",
            "=CMD|'/C calc'!A0",
            '=HYPERLINK("http://example.invalid","Click")',
            "+1+1",
            "+cmd|'/C calc'!A0",
            "+1-555-0100",
            "-1+1",
            "-2*3",
            "-SUM(A1:A5)",
            "-cmd|'/C calc'!A0",
            "-A1",
            "@SUM(1,1)",
            "@A1",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                safe = sanitize_csv_cell(payload)
                self.assertEqual(safe, "'" + payload)
                self.assertTrue(_is_spreadsheet_safe_cell(safe))

    def test_leading_whitespace_tabs_and_embedded_control_chars_are_neutralized(self):
        payloads = [
            " =1+1",
            "  +1+1",
            "   -1+1",
            "  @SUM(1,1)",
            "\t=1+1",
            "\tHello",
            "\r=1+1",
            "\rHello",
            "\n=1+1",
            "\u00a0=1+1",
            " \t+cmd|'/C calc'!A0",
            "\x00=1+1",
            "\x0b=1+1",
            " \x1f+1+1",
            "\x07-2*3",
            "\x7f@SUM(1,1)",
            "=1+\x001",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                safe = sanitize_csv_cell(payload)
                self.assertEqual(safe, "'" + payload)
                self.assertTrue(_is_spreadsheet_safe_cell(safe))

    def test_already_quoted_formula_is_not_double_prefixed(self):
        self.assertEqual(sanitize_csv_cell("'=1+1"), "'=1+1")
        self.assertEqual(sanitize_csv_cell("'+1+1"), "'+1+1")

    def test_ordinary_negative_numbers_and_numeric_values_preserved(self):
        for val in ("-42", "-123.45", "-0", "-0.5", "-.25", "0", "42", "123.45", "00123"):
            with self.subTest(val=val):
                self.assertEqual(sanitize_csv_cell(val), val)
                self.assertTrue(_is_spreadsheet_safe_cell(val))

        # Native Python / NumPy numeric types remain untouched
        for num in (0, 42, -42, 0.75, -0.85, np.int64(-10), np.float64(-3.14), None):
            self.assertEqual(sanitize_csv_cell(num), num)

        # Leading-space negative number is neutralized because spreadsheets may trim spaces
        self.assertEqual(sanitize_csv_cell(" -42"), "' -42")
        self.assertEqual(sanitize_csv_cell("\t-42"), "'\t-42")

    def test_unicode_devanagari_identifiers_dates_and_business_text_preserved(self):
        legitimate_values = [
            "आज मौसम बहुत सुहावना है।",
            "आज हवामान खूप छान आहे!",
            "दर्\u200dया",
            "Café & Müller GmbH — €500",
            "INV-1042",
            "CUST-401",
            "2026-03-15",
            "March 15, 2026",
            "Quarterly cloud hosting invoice for Acme Corp.",
            "  Alpha Contract  ",
            "  ",
            "",
            "---",
        ]
        for val in legitimate_values:
            with self.subTest(val=val):
                self.assertEqual(sanitize_csv_cell(val), val)
                self.assertTrue(_is_spreadsheet_safe_cell(val))


class TestAllEightCsvExportPathsProtected(unittest.TestCase):
    """Verify all 8 CSV exports + 4 Manual/PDF reports neutralize formulas and preserve raw state."""

    def test_all_eight_csv_exports_neutralize_formulas_and_preserve_in_memory_dataset(self):
        csv_text = (
            '"=CMD|bad_header",Notes,Amount,Reference\n'
            '"=1+1",GroupDupA,-42.50,INV-101\n'
            '"=1+1",GroupDupB,100,INV-102\n'
            '" +SUM(1,2) customer invoice",PotA,-10,2026-03-15\n'
            '" +SUM(1,2) client billing",PotB,250,2026-03-15\n'
            '"\t=HYPERLINK(""http://x"",""y"") USD 100",CritA,100,ACC-1\n'
            '"\t=HYPERLINK(""http://x"",""y"") USD 500",CritB,500,ACC-2\n'
            '"@SUM(1,1) आज हवामान खूप छान आहे!",UniqueFormula,-0.5,मराठी\n'
            '"-2+3 malformed expression",UniqueNegExpr,0,ID-9\n'
            '"-99.95",UniqueNegNum,-99.95,NUM-1\n'
        )
        dataset = parse_csv_bytes_with_dataset(csv_text.encode("utf-8"))
        orig_snapshot = (dataset.headers, tuple((r.row_index, r.record_number, r.cells) for r in dataset.rows))

        # 9 analyzed records:
        # 0,1: Group 1 (=1+1)
        # 2,3: Potential Match (+SUM...)
        # 4,5: Critical Difference (\t=HYPERLINK...)
        # 6: Unique (@SUM...)
        # 7: Unique (-2+3...)
        # 8: Unique (-99.95)
        v_g1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_pot_a = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_pot_b = np.array([0.0, 0.72, np.sqrt(1 - 0.72**2), 0.0, 0.0, 0.0], dtype=float)
        v_crit_a = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=float)
        v_crit_b = np.array([0.0, 0.0, 0.0, 0.94, np.sqrt(1 - 0.94**2), 0.0], dtype=float)
        v_u1 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=float)
        v_u2 = np.array([0.0, 0.0, 0.3, 0.0, 0.95, 0.0], dtype=float)
        v_u3 = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.97], dtype=float)
        # Make u1/u2/u3 clearly distinct from everything else
        v_u1 = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=float)
        v_u2 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=float)
        v_u3 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=float)
        pad = lambda v: np.pad(v, (0, 1)) if len(v) == 6 else v
        embs = np.vstack([pad(v_g1), pad(v_g1), pad(v_pot_a), pad(v_pot_b), pad(v_crit_a), pad(v_crit_b), v_u1, v_u2, v_u3])

        result = run_analysis_pipeline(
            records=list(dataset.records),
            translate_fn=lambda x: x,
            clean_fn=clean_text,
            encode_fn=lambda texts: embs,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [t.split()[0]] if t.split() else [],
            source_record_indices=dataset.record_row_indices,
        )
        n = len(result["cleaned_data"])
        groups = compute_connected_clusters(result["hybrid_matrix"], 0.75, record_count=n)
        detailed_pairs = extract_threshold_pairs(result["hybrid_matrix"], 0.75, record_count=n)
        candidates = extract_semantic_candidate_review_pairs(
            result["similarity_matrix"],
            result["hybrid_matrix"],
            result["pair_analyses"],
            0.75,
            record_count=n,
        )
        blocked = extract_conflict_review_pairs(
            result["similarity_matrix"],
            result["hybrid_matrix"],
            result["pair_analyses"],
            0.75,
            record_count=n,
        )
        plan = build_csv_review_plan(
            csv_dataset=dataset,
            record_indices=result["record_indices"],
            groups=groups,
            raw_similarity_matrix=result["similarity_matrix"],
            similarity_matrix=result["hybrid_matrix"],
            pair_analyses=result["pair_analyses"],
            candidate_review_pairs=candidates,
            blocked_review_pairs=blocked,
            item_keywords=result["keywords"],
        )

        decisions = create_empty_review_decisions(run_id=1)
        set_confirmed_group_decision(decisions, (0, 1), GROUP_ACTION_KEEP_ONE, (0,))
        set_critical_difference_decision(decisions, 4, 5, CRITICAL_DECISION_KEEP_A)

        bundle = generate_validated_csv_export_bundle(
            csv_dataset=dataset,
            review_plan=plan,
            decisions_state=decisions,
            total_matches=len(detailed_pairs),
            threshold=0.75,
            source_name="=CMD|source_name.csv",
        )

        # 1) Original uploaded dataset in memory is strictly untouched
        self.assertEqual(
            (dataset.headers, tuple((r.row_index, r.record_number, r.cells) for r in dataset.rows)),
            orig_snapshot,
        )
        self.assertEqual(bundle.reconciliation.original_count, 9)
        self.assertEqual(bundle.reconciliation.retained_count, 7)
        self.assertEqual(bundle.reconciliation.excluded_count, 2)

        # 2) Every single cell in ALL 8 exported CSV payloads is spreadsheet-safe
        all_eight = {
            "cleaned": bundle.cleaned_csv_bytes,
            "excluded": bundle.excluded_csv_bytes,
            "confirmed_groups": bundle.confirmed_groups_bytes,
            "unique_records": bundle.unique_records_bytes,
            "potential_matches": bundle.potential_matches_bytes,
            "critical_differences": bundle.critical_differences_bytes,
            "audit": bundle.audit_bytes,
            "summary": bundle.summary_bytes,
        }
        for name, payload in all_eight.items():
            rows = _parse_csv_bytes(payload)
            self.assertGreaterEqual(len(rows), 1, name)
            for r_idx, row in enumerate(rows):
                for c_idx, cell in enumerate(row):
                    self.assertTrue(
                        _is_spreadsheet_safe_cell(cell),
                        f"{name} export row {r_idx} col {c_idx} unsafe: {cell!r}",
                    )

        # 3) Verify specific preserved vs neutralized values in Cleaned & Unique & Audit
        cleaned_rows = _parse_csv_bytes(bundle.cleaned_csv_bytes)
        self.assertEqual(cleaned_rows[0][0], "'=CMD|bad_header")
        self.assertEqual(cleaned_rows[1][0], "'=1+1")
        self.assertEqual(cleaned_rows[1][2], "-42.50")  # ordinary negative number preserved
        self.assertEqual(cleaned_rows[2][0], "' +SUM(1,2) customer invoice")
        self.assertEqual(cleaned_rows[4][0], "'\t=HYPERLINK(\"http://x\",\"y\") USD 100")
        self.assertEqual(cleaned_rows[5][0], "'@SUM(1,1) आज हवामान खूप छान आहे!")
        self.assertEqual(cleaned_rows[6][0], "'-2+3 malformed expression")
        self.assertEqual(cleaned_rows[7][0], "-99.95")  # ordinary negative number preserved

        excluded_rows = _parse_csv_bytes(bundle.excluded_csv_bytes)
        self.assertEqual(excluded_rows[0][4], "'=CMD|bad_header")
        self.assertEqual(excluded_rows[1][4], "'=1+1")
        self.assertEqual(excluded_rows[2][4], "'\t=HYPERLINK(\"http://x\",\"y\") USD 500")

        audit_rows = _parse_csv_bytes(bundle.audit_bytes)
        self.assertEqual(audit_rows[1][9], "'=CMD|source_name.csv")  # Source column protected

        summary_rows = _parse_csv_bytes(bundle.summary_bytes)
        summary_map = dict(summary_rows[1:])
        self.assertEqual(summary_map["Input Source"], "'=CMD|source_name.csv")

    def test_manual_and_pdf_report_exports_neutralize_formulas_and_keep_numbers(self):
        original_data = [
            "=1+1 formula",
            "=1+1 formula",
            "+cmd|'/C calc'!A0",
            "-1+1 border",
            "@SUM(1,1) USD 100",
            "@SUM(1,1) USD 500",
        ]
        raw_sim = np.eye(6, dtype=float)
        raw_sim[0, 1] = raw_sim[1, 0] = 1.0
        raw_sim[4, 5] = raw_sim[5, 4] = 0.92

        df_dups = build_duplicate_records_report(
            original_data,
            groups=[[0, 1]],
            detailed_pairs=[(0, 1, 1.0)],
            raw_similarity_matrix=raw_sim,
            source_name="=evil_source.pdf",
        )
        df_cand = build_potential_matches_report(
            original_data,
            candidate_review_pairs=[
                {"i": 2, "j": 3, "hybrid_score": 0.68, "semantic_score": 0.68, "reason": "=borderline"}
            ],
            threshold=0.75,
            source_name="=evil_source.pdf",
        )
        df_crit = build_critical_differences_report(
            original_data,
            blocked_review_pairs=[
                {
                    "i": 4,
                    "j": 5,
                    "semantic_score": 0.92,
                    "hybrid_score": 0.62,
                    "analysis": {
                        "detected_signals": [{"signal_type": "numeric_difference", "detail_a": "100", "detail_b": "500"}],
                        "risk_flags": ["=risk"],
                    },
                }
            ],
            source_name="=evil_source.pdf",
        )
        df_summary = build_analysis_summary_report(
            total_records=6,
            total_groups=1,
            total_matches=1,
            potential_matches_count=1,
            critical_differences_count=1,
            threshold=0.75,
            source_name="=evil_source.pdf",
        )
        df_nums = pd.DataFrame(
            [
                {"Label": "=CMD|test", "NegInt": -42, "PosFloat": 0.85, "NegFloat": -0.25, "Control": "\x00=1+1"},
            ]
        )

        # Verify caller DataFrames are not mutated
        self.assertEqual(df_dups.iloc[0]["Record_A_Text"], "=1+1 formula")
        self.assertEqual(df_nums.iloc[0]["Label"], "=CMD|test")

        for df in (df_dups, df_cand, df_crit, df_summary, df_nums):
            rows = _parse_csv_bytes(dataframe_to_csv_bytes(df))
            for row in rows:
                for cell in row:
                    self.assertTrue(_is_spreadsheet_safe_cell(cell), f"Unsafe cell {cell!r}")

        num_rows = _parse_csv_bytes(dataframe_to_csv_bytes(df_nums))
        self.assertEqual(num_rows[1], ["'=CMD|test", "-42", "0.85", "-0.25", "'\x00=1+1"])

    def test_app_download_buttons_emit_formula_safe_csv_bytes(self):
        csv_payload = (
            "Record_Text,Balance,Notes\n"
            '"=CMD|calc",100,Dup1\n'
            '"=CMD|calc",-42.50,Dup2\n'
            '"@SUM(1,1) unique text",-15,Unique\n'
        ).encode("utf-8")

        class FakeUpload:
            name = "=upload_source.csv"
            size = len(csv_payload)

            def getvalue(self):
                return csv_payload

        class FakeModel:
            def encode(self, texts):
                return np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=float)

        captured = {}
        orig_download_button = st.download_button

        def wrapped_download_button(*args, **kwargs):
            file_name = kwargs.get("file_name", args[2] if len(args) > 2 else "")
            data = kwargs.get("data", args[1] if len(args) > 1 else b"")
            key = str(kwargs.get("key", ""))
            if key.startswith("results_dl_"):
                captured[file_name] = data
            return orig_download_button(*args, **kwargs)

        orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()
        try:
            with patch("model_utils.SentenceTransformer", return_value=FakeModel()), patch(
                "streamlit.file_uploader", return_value=FakeUpload()
            ), patch("streamlit.download_button", side_effect=wrapped_download_button):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                at.session_state["_w_csv_file"] = FakeUpload()
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()

                self.assertEqual(list(at.exception), [])
                self.assertEqual(len(captured), 8)
                for fname, payload in captured.items():
                    for row in _parse_csv_bytes(payload):
                        for cell in row:
                            self.assertTrue(_is_spreadsheet_safe_cell(cell), f"{fname}: unsafe cell {cell!r}")
                # In-memory dataset stays unmodified
                self.assertEqual(at.session_state["csv_dataset"].rows[0].cells[0], "=CMD|calc")
        finally:
            st.cache_resource.clear()
            os.chdir(orig_cwd)


if __name__ == "__main__":
    unittest.main()
