"""Focused tests for T-20C safe CSV cleaning, reconciliation, and 8 downloadable reports."""

import csv
import io
import os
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from export_utils import (
    export_cleaned_csv_bytes,
    export_excluded_records_csv_bytes,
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
    CRITICAL_DECISION_KEEP_B,
    CRITICAL_DECISION_KEEP_BOTH,
    DISPOSITION_EXCLUDED,
    DISPOSITION_RETAINED,
    GROUP_ACTION_KEEP_ALL,
    GROUP_ACTION_KEEP_MULTIPLE,
    GROUP_ACTION_KEEP_ONE,
    GROUP_ACTION_NOT_DUPLICATES,
    POTENTIAL_DECISION_CONFIRM,
    POTENTIAL_DECISION_LATER,
    POTENTIAL_DECISION_REJECT,
    ReconciliationError,
    ReconciliationResult,
    RecordDisposition,
    build_csv_review_plan,
    create_empty_review_decisions,
    reconcile_csv_decisions,
    set_confirmed_group_decision,
    set_critical_difference_decision,
    set_potential_match_decision,
    validate_reconciliation,
)
from text_utils import clean_text
from upload_utils import parse_csv_bytes_with_dataset

APP_PATH = str(REPO_ROOT / "app.py")


def _parse_csv_bytes_rows(raw_bytes):
    text = raw_bytes.decode("utf-8-sig")
    return list(csv.reader(io.StringIO(text)))


class TestCsvCleaningAndReconciliation(unittest.TestCase):
    """Comprehensive unit tests for T-20C reconciliation, cleaning rules, and 8 CSV exports."""

    def _build_rich_fixture(self):
        # 12 original rows (0-based 0..11, 1-based Record #1..#12):
        # 0: Group 1 (3 records) - Hindi/Marathi + quotes + commas
        # 1: Blank first col (unanalyzed) - empty cells
        # 2: Group 1 (3 records) - same col1, different Owner/Amount
        # 3: Group 1 (3 records) - semantic paraphrase
        # 4: Potential Match A
        # 5: Potential Match B
        # 6: Critical Difference A (USD 100)
        # 7: Critical Difference B (USD 500)
        # 8: Unique analyzed record (Marathi + empty cell)
        # 9: Group 2 (2 records) - leading zeros preserved
        # 10: Group 2 (2 records)
        # 11: Punctuation-only first col ("---") -> unanalyzed
        csv_text = (
            "Summary,,Owner,Amount,Summary\n"
            '"Quarterly, ""Alpha"" report",  ,Alice,00100,DupNote1\n'
            ",OnlyCol2,,NA,BlankRow\n"
            '"Quarterly, ""Alpha"" report",Sub2,Bob,00200,DupNote2\n'
            "Quarterly Alpha summary report,Sub3,Carol,00300,DupNote3\n"
            "Customer onboarding started,PM,Dave,,Pot1\n"
            "Client account activation initiated,PM,Eve,,Pot2\n"
            "Invoice total USD 100,CR,Frank,100,Crit1\n"
            "Invoice total USD 500,CR,Grace,500,Crit2\n"
            "आज हवामान खूप छान आहे!,,Hank,,MarathiUnique\n"
            "Annual audit signed,G2,Ivy,00050,Audit1\n"
            "Annual audit signed,G2,Jack,00051,Audit2\n"
            "---,Skipped,Kira,0,PunctRow\n"
        )
        dataset = parse_csv_bytes_with_dataset(csv_text.encode("utf-8"))

        # 10 matched records (row 1 blank skipped at parse; row 11 '---' skipped by clean_text)
        # Wait: row 11 '---' IS in dataset.records (11 records), then dropped by clean_text!
        v_g1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_g1_var = np.array([0.89, np.sqrt(1 - 0.89**2), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_pot_a = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_pot_b = np.array([0.0, 0.0, 0.72, np.sqrt(1 - 0.72**2), 0.0, 0.0, 0.0], dtype=float)
        v_crit_a = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=float)
        v_crit_b = np.array([0.0, 0.0, 0.0, 0.0, 0.93, np.sqrt(1 - 0.93**2), 0.0], dtype=float)
        v_uniq = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_g2 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=float)
        # 10 surviving cleaned records: rows 0, 2, 3, 4, 5, 6, 7, 8, 9, 10
        embs = np.vstack([v_g1, v_g1, v_g1_var, v_pot_a, v_pot_b, v_crit_a, v_crit_b, v_uniq, v_g2, v_g2])

        result = run_analysis_pipeline(
            records=list(dataset.records),
            translate_fn=lambda x: x,
            clean_fn=clean_text,
            encode_fn=lambda texts: embs,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [t.split()[0]],
            source_record_indices=dataset.record_row_indices,
        )
        groups = compute_connected_clusters(result["hybrid_matrix"], 0.75, record_count=len(result["cleaned_data"]))
        detailed_pairs = extract_threshold_pairs(result["hybrid_matrix"], 0.75, record_count=len(result["cleaned_data"]))
        candidates = extract_semantic_candidate_review_pairs(
            result["similarity_matrix"],
            result["hybrid_matrix"],
            result["pair_analyses"],
            0.75,
            record_count=len(result["cleaned_data"]),
        )
        blocked = extract_conflict_review_pairs(
            result["similarity_matrix"],
            result["hybrid_matrix"],
            result["pair_analyses"],
            0.75,
            record_count=len(result["cleaned_data"]),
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
        return dataset, result, detailed_pairs, plan

    def test_unresolved_defaults_retain_all_records_and_never_exclude(self):
        dataset, _, detailed_pairs, plan = self._build_rich_fixture()
        state = create_empty_review_decisions(run_id=1)

        bundle = generate_validated_csv_export_bundle(
            csv_dataset=dataset,
            review_plan=plan,
            decisions_state=state,
            total_matches=len(detailed_pairs),
            threshold=0.75,
            source_name="rich.csv",
        )
        rec = bundle.reconciliation
        self.assertTrue(rec.is_valid)
        self.assertEqual(rec.original_count, 12)
        self.assertEqual(rec.retained_count, 12)
        self.assertEqual(rec.excluded_count, 0)
        self.assertEqual(rec.unresolved_decisions_count, 4)
        self.assertEqual(rec.retained_row_indices, tuple(range(12)))
        self.assertEqual(rec.excluded_row_indices, ())

        cleaned_rows = _parse_csv_bytes_rows(bundle.cleaned_csv_bytes)
        self.assertEqual(cleaned_rows[0], ["Summary", "", "Owner", "Amount", "Summary"])
        self.assertEqual(len(cleaned_rows), 13)  # header + 12 original rows in exact order
        self.assertEqual(cleaned_rows[1], ['Quarterly, "Alpha" report', "  ", "Alice", "00100", "DupNote1"])
        self.assertEqual(cleaned_rows[9], ["आज हवामान खूप छान आहे!", "", "Hank", "", "MarathiUnique"])

        excluded_rows = _parse_csv_bytes_rows(bundle.excluded_csv_bytes)
        self.assertEqual(len(excluded_rows), 1)  # header only

    def test_all_decision_combinations_cleaning_exports_and_immutability(self):
        dataset, _, detailed_pairs, plan = self._build_rich_fixture()
        orig_snapshot = (dataset.headers, tuple((r.row_index, r.record_number, r.cells) for r in dataset.rows))
        state = create_empty_review_decisions(run_id=1)

        # Group 1 (rows 0, 2, 3): Keep multiple (0, 3) -> exclude row 2 (Record #3)
        set_confirmed_group_decision(state, (0, 2, 3), GROUP_ACTION_KEEP_MULTIPLE, (0, 3))
        # Group 2 (rows 9, 10): Keep one (row 10) -> exclude row 9 (Record #10)
        set_confirmed_group_decision(state, (9, 10), GROUP_ACTION_KEEP_ONE, (10,))
        # Potential match (rows 4, 5): Confirm as duplicate, keep row 4 -> exclude row 5 (Record #6)
        set_potential_match_decision(state, 4, 5, POTENTIAL_DECISION_CONFIRM, (4,))
        # Critical difference (rows 6, 7): Keep A (row 6) -> exclude row 7 (Record #8)
        set_critical_difference_decision(state, 6, 7, CRITICAL_DECISION_KEEP_A)

        bundle = generate_validated_csv_export_bundle(
            csv_dataset=dataset,
            review_plan=plan,
            decisions_state=state,
            total_matches=len(detailed_pairs),
            threshold=0.75,
            source_name="rich.csv",
        )

        # Original dataset strictly unmodified
        self.assertEqual(
            (dataset.headers, tuple((r.row_index, r.record_number, r.cells) for r in dataset.rows)),
            orig_snapshot,
        )

        rec = bundle.reconciliation
        self.assertEqual(rec.original_count, 12)
        self.assertEqual(rec.retained_count, 8)
        self.assertEqual(rec.excluded_count, 4)
        self.assertEqual(rec.unresolved_decisions_count, 0)
        self.assertEqual(rec.excluded_row_indices, (2, 5, 7, 9))
        self.assertEqual(rec.retained_row_indices, (0, 1, 3, 4, 6, 8, 10, 11))

        # 1) Cleaned Dataset CSV preserves exact headers, cells, row order, Unicode, quotes, empty cells
        cleaned_rows = _parse_csv_bytes_rows(bundle.cleaned_csv_bytes)
        self.assertEqual(cleaned_rows[0], ["Summary", "", "Owner", "Amount", "Summary"])
        self.assertEqual(len(cleaned_rows), 9)  # header + 8 retained rows
        self.assertEqual([r[2] for r in cleaned_rows[1:]], ["Alice", "", "Carol", "Dave", "Frank", "Hank", "Jack", "Kira"])
        self.assertEqual(cleaned_rows[2][1], "OnlyCol2")

        # 2) Excluded Records CSV has reasons, decision types, retained refs, and all original columns
        excl_rows = _parse_csv_bytes_rows(bundle.excluded_csv_bytes)
        self.assertEqual(
            excl_rows[0],
            [
                "Original_Record_Number",
                "Exclusion_Reason",
                "Decision_Type",
                "Retained_Record_References",
                "Summary",
                "",
                "Owner",
                "Amount",
                "Summary",
            ],
        )
        self.assertEqual(len(excl_rows), 5)  # header + 4 excluded rows (#3, #6, #8, #10)
        self.assertEqual([r[0] for r in excl_rows[1:]], ["3", "6", "8", "10"])
        self.assertIn("Record #1, Record #4", excl_rows[1][3])
        self.assertEqual(excl_rows[1][6], "Bob")
        self.assertEqual(excl_rows[2][3], "Record #5")
        self.assertEqual(excl_rows[3][3], "Record #7")
        self.assertEqual(excl_rows[4][3], "Record #11")

        # 3) Confirmed Duplicate Groups Report
        grp_df = pd.read_csv(io.BytesIO(bundle.confirmed_groups_bytes))
        self.assertEqual(len(grp_df), 2)
        self.assertEqual(grp_df.iloc[0]["Retained_Record_Numbers"], "1, 4")
        self.assertEqual(str(grp_df.iloc[0]["Excluded_Record_Numbers"]), "3")

        # 4) Unique Records Report includes analyzed unique (#9) + unanalyzed (#2, #12)
        uniq_rows = _parse_csv_bytes_rows(bundle.unique_records_bytes)
        self.assertEqual([r[0] for r in uniq_rows[1:]], ["2", "9", "12"])
        self.assertTrue(all(r[2] == DISPOSITION_RETAINED for r in uniq_rows[1:]))

        # 5) Potential Matches Report
        pot_df = pd.read_csv(io.BytesIO(bundle.potential_matches_bytes))
        self.assertEqual(len(pot_df), 1)
        self.assertEqual(pot_df.iloc[0]["User_Decision"], "Confirmed as Duplicates")
        self.assertEqual(str(pot_df.iloc[0]["Retained_Record_Numbers"]), "5")

        # 6) Critical Differences Report
        crit_df = pd.read_csv(io.BytesIO(bundle.critical_differences_bytes))
        self.assertEqual(len(crit_df), 1)
        self.assertIn("Keep Record #7", crit_df.iloc[0]["User_Decision"])
        self.assertIn("numeric_difference", crit_df.iloc[0]["Detected_Conflicts"])

        # 7) Audit Report covers all 12 rows once each
        audit_df = pd.read_csv(io.BytesIO(bundle.audit_bytes))
        self.assertEqual(list(audit_df["Original_Record_Number"]), list(range(1, 13)))
        self.assertEqual(sum(audit_df["Final_Disposition"] == DISPOSITION_RETAINED), 8)
        self.assertEqual(sum(audit_df["Final_Disposition"] == DISPOSITION_EXCLUDED), 4)

        # 8) Summary Report contains reconciliation metrics
        summary_df = pd.read_csv(io.BytesIO(bundle.summary_bytes))
        summary_map = dict(zip(summary_df["Metric"], summary_df["Value"]))
        self.assertEqual(summary_map["Original CSV Records"], "12")
        self.assertEqual(summary_map["Retained Records"], "8")
        self.assertEqual(summary_map["Excluded Records"], "4")
        self.assertIn("Verified", summary_map["Reconciliation Status"])

    def test_keep_all_not_duplicates_potential_reject_and_confirm_without_exclusion(self):
        dataset, _, detailed_pairs, plan = self._build_rich_fixture()
        state = create_empty_review_decisions(run_id=1)

        set_confirmed_group_decision(state, (0, 2, 3), GROUP_ACTION_KEEP_ALL)
        set_confirmed_group_decision(state, (9, 10), GROUP_ACTION_NOT_DUPLICATES)
        # Confirmed potential match with NO single-record exclusion (kept=()) -> both retained!
        set_potential_match_decision(state, 4, 5, POTENTIAL_DECISION_CONFIRM, ())
        set_critical_difference_decision(state, 6, 7, CRITICAL_DECISION_KEEP_BOTH)

        rec = reconcile_csv_decisions(dataset, plan, state)
        self.assertEqual(rec.retained_count, 12)
        self.assertEqual(rec.excluded_count, 0)

        # Rejecting potential match and keep_b on critical difference
        set_potential_match_decision(state, 4, 5, POTENTIAL_DECISION_REJECT)
        set_critical_difference_decision(state, 6, 7, CRITICAL_DECISION_KEEP_B)
        rec2 = reconcile_csv_decisions(dataset, plan, state)
        self.assertEqual(rec2.retained_count, 11)
        self.assertEqual(rec2.excluded_count, 1)
        self.assertEqual(rec2.excluded_row_indices, (6,))

    def test_overlapping_comparison_pairs_produce_single_safe_disposition(self):
        # Row 0 & Row 1 in Confirmed Group 1 (keep 0, exclude 1)
        # Row 1 also appears in Potential Match (1, 2) left for later -> Row 1 still excluded by Group 1
        # Row 2 appears in Potential Match (1, 2) confirmed keeping 1 (exclude 2) AND unresolved Critical Difference (2, 3)
        # -> Row 2 MUST be protected as RETAINED because of unresolved Critical Difference (2, 3)!
        csv_text = (
            "Text,Note\n"
            "Alpha budget,R1\n"
            "Alpha budget,R2\n"
            "Alpha forecast USD 100,R3\n"
            "Alpha forecast USD 500,R4\n"
        )
        dataset = parse_csv_bytes_with_dataset(csv_text.encode("utf-8"))
        embs = np.array(
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.65, 0.76, 0.0],
                [0.60, 0.74, 0.30],
            ],
            dtype=float,
        )
        # Manually construct a review plan with overlapping groups & pairs
        result = run_analysis_pipeline(
            records=list(dataset.records),
            translate_fn=lambda x: x,
            clean_fn=clean_text,
            encode_fn=lambda texts: embs,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [t.split()[0]],
            source_record_indices=dataset.record_row_indices,
        )
        plan = build_csv_review_plan(
            csv_dataset=dataset,
            record_indices=result["record_indices"],
            groups=[[0, 1]],
            raw_similarity_matrix=result["similarity_matrix"],
            similarity_matrix=result["hybrid_matrix"],
            pair_analyses=result["pair_analyses"],
            candidate_review_pairs=[
                {
                    "i": 1,
                    "j": 2,
                    "semantic_score": 0.65,
                    "hybrid_score": 0.65,
                    "reason": "Overlap candidate",
                }
            ],
            blocked_review_pairs=[
                {
                    "i": 2,
                    "j": 3,
                    "semantic_score": 0.95,
                    "hybrid_score": 0.65,
                    "analysis": {
                        "detected_signals": [{"signal_type": "numeric_difference", "detail_a": "100", "detail_b": "500"}],
                        "risk_flags": ["numeric_difference: 100 != 500"],
                    },
                }
            ],
        )
        state = create_empty_review_decisions(run_id=1)
        # Case A: Conflicting explicit keep on Row 1 in Potential Match (1, 2) protects Row 1 from accidental exclusion
        set_confirmed_group_decision(state, (0, 1), GROUP_ACTION_KEEP_ONE, (0,))
        set_potential_match_decision(state, 1, 2, POTENTIAL_DECISION_CONFIRM, (1,))
        rec_conflict = reconcile_csv_decisions(dataset, plan, state)
        self.assertEqual(rec_conflict.retained_row_indices, (0, 1, 2, 3))
        self.assertEqual(rec_conflict.excluded_row_indices, ())

        # Case B: Potential Match (1, 2) tries to exclude Row 2 (keeping 1 or leaving for later),
        # while Group (0, 1) excludes Row 1 (keeping 0) and Critical Difference (2, 3) is unresolved:
        # -> Row 1 is EXCLUDED by Group (0, 1) (once!), Row 2 is protected by unresolved Critical Difference (2, 3).
        set_potential_match_decision(state, 1, 2, POTENTIAL_DECISION_LATER)
        rec = reconcile_csv_decisions(dataset, plan, state)
        self.assertEqual(rec.original_count, 4)
        self.assertEqual(len(rec.dispositions), 4)
        self.assertEqual(rec.excluded_row_indices, (1,))
        self.assertEqual(rec.retained_row_indices, (0, 2, 3))

    def test_reconciliation_validation_blocks_corrupt_exports(self):
        dataset = parse_csv_bytes_with_dataset(b"Text\nAlpha\nBeta\n")

        # 1) Overlap between retained and excluded
        bad_overlap = ReconciliationResult(
            dispositions=(
                RecordDisposition(0, 1, DISPOSITION_RETAINED, "Unique", "Default", "Unique", "Keep", "", ""),
                RecordDisposition(1, 2, DISPOSITION_RETAINED, "Unique", "Default", "Unique", "Keep", "", ""),
            ),
            retained_row_indices=(0, 1),
            excluded_row_indices=(1,),
            original_count=2,
            retained_count=2,
            excluded_count=1,
            unresolved_decisions_count=0,
            is_valid=True,
            validation_errors=(),
        )
        with self.assertRaises(ReconciliationError):
            validate_reconciliation(bad_overlap, dataset)
        with self.assertRaises(ReconciliationError):
            export_cleaned_csv_bytes(dataset, bad_overlap)
        with self.assertRaises(ReconciliationError):
            export_excluded_records_csv_bytes(dataset, bad_overlap)

        # 2) Missing row / wrong count
        bad_missing = ReconciliationResult(
            dispositions=(
                RecordDisposition(0, 1, DISPOSITION_RETAINED, "Unique", "Default", "Unique", "Keep", "", ""),
            ),
            retained_row_indices=(0,),
            excluded_row_indices=(),
            original_count=2,
            retained_count=1,
            excluded_count=0,
            unresolved_decisions_count=0,
            is_valid=True,
            validation_errors=(),
        )
        with self.assertRaises(ReconciliationError):
            validate_reconciliation(bad_missing, dataset)


class TestAppCsvDownloadResultsAndReconciliationBlocking(unittest.TestCase):
    """AppTest verifying Download Results section, actual CSV download bytes, and error blocking."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_app_download_results_section_and_blocked_reconciliation_ui(self):
        class FakeUpload:
            def __init__(self, name, payload):
                self.name = name
                self._payload = payload
                self.size = len(payload)

            def getvalue(self):
                return self._payload

        csv_payload = (
            'Title,Department,Notes\n'
            '"Invoice #101, Acme",Finance,"First copy"\n'
            '"Invoice #101, Acme",Procurement,"Second copy"\n'
            'आज हवामान खूप छान आहे!,Marathi,"Unique entry"\n'
        ).encode("utf-8")
        csv_upload = FakeUpload("cleaning_test.csv", csv_payload)
        embs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=float)

        class FakeModel:
            def encode(self, texts):
                return embs

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            with patch("streamlit.file_uploader", return_value=csv_upload):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                at.session_state["_w_csv_file"] = csv_upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()

                self.assertEqual(list(at.exception), [])
                md = "\n".join(m.value for m in at.markdown)
                self.assertIn("Download Results", md)
                self.assertIn("Reconciliation Status:", md)
                self.assertIn("Original (3) = Retained (3) + Excluded (0)", md)

                # Choose "Keep this record (#1)" in Group 1 -> Retained=2, Excluded=1
                next(b for b in at.button if b.label == "Keep this record (#1)").click()
                at.run()
                self.assertEqual(list(at.exception), [])
                md_after = "\n".join(m.value for m in at.markdown)
                self.assertIn("Original (3) = Retained (2) + Excluded (1)", md_after)

                # Verify Downloads page also shows all 8 validated CSV reports
                next(b for b in at.button if b.label == "Download Reports").click()
                at.run()
                self.assertEqual(list(at.exception), [])
                dl_md = "\n".join(m.value for m in at.markdown)
                for title in (
                    "Cleaned Dataset",
                    "Excluded Records",
                    "Confirmed Duplicate Groups Report",
                    "Unique Records Report",
                    "Potential Matches Report",
                    "Critical Differences Report",
                    "Review Decision Audit Report",
                    "Analysis Summary Report",
                ):
                    self.assertIn(title, dl_md)

                # If reconciliation fails, downloads are blocked and clear error is shown
                with patch(
                    "export_utils.reconcile_csv_decisions",
                    side_effect=ReconciliationError("Simulated reconciliation mismatch"),
                ):
                    at.run()
                    self.assertEqual(list(at.exception), [])
                    self.assertTrue(any("Export blocked" in e.value for e in at.error))
                    blocked_md = "\n".join(m.value for m in at.markdown)
                    self.assertNotIn("Reconciliation Status:</strong> Verified", blocked_md)


if __name__ == "__main__":
    unittest.main()
