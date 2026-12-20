"""Focused unit and AppTest tests for T-20B user-controlled CSV duplicate review."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from html_utils import build_csv_row_card_html, clean_html_for_markdown
from pipeline_utils import (
    compute_connected_clusters,
    extract_conflict_review_pairs,
    extract_semantic_candidate_review_pairs,
    run_analysis_pipeline,
)
from review_utils import (
    CRITICAL_DECISION_KEEP_A,
    CRITICAL_DECISION_KEEP_B,
    CRITICAL_DECISION_KEEP_BOTH,
    CRITICAL_DECISION_PENDING,
    GROUP_ACTION_KEEP_ALL,
    GROUP_ACTION_KEEP_MULTIPLE,
    GROUP_ACTION_KEEP_ONE,
    GROUP_ACTION_NOT_DUPLICATES,
    GROUP_ACTION_PENDING,
    POTENTIAL_DECISION_CONFIRM,
    POTENTIAL_DECISION_LATER,
    POTENTIAL_DECISION_REJECT,
    build_csv_review_plan,
    compute_review_progress,
    create_empty_review_decisions,
    ensure_review_decisions_for_run,
    get_confirmed_group_decision,
    get_critical_difference_decision,
    get_potential_match_decision,
    is_confirmed_group_resolved,
    is_critical_difference_resolved,
    is_potential_match_resolved,
    set_confirmed_group_decision,
    set_critical_difference_decision,
    set_potential_match_decision,
)
from text_utils import clean_text
from upload_utils import parse_csv_bytes_with_dataset

APP_PATH = str(REPO_ROOT / "app.py")


class TestCsvReviewPlanAndDecisions(unittest.TestCase):
    """Unit tests covering groups (2 & >2), decisions, conflicts, unique rows, and ID integrity."""

    def _build_sample_dataset_and_plan(self):
        # Rows (0-based):
        # 0: Duplicate Group 1 (3-record group) - Record #1
        # 1: Blank first column (unanalyzed)     - Record #2
        # 2: Duplicate Group 1 (3-record group) - Record #3
        # 3: Duplicate Group 1 (3-record group) - Record #4
        # 4: Potential Match A                  - Record #5
        # 5: Potential Match B                  - Record #6
        # 6: Critical Difference A (USD 100)    - Record #7
        # 7: Critical Difference B (USD 500)    - Record #8
        # 8: Unique Record                      - Record #9
        # 9: Duplicate Group 2 (2-record group) - Record #10
        # 10: Duplicate Group 2 (2-record group)- Record #11
        csv_text = (
            "Summary,Owner,Amount,Notes\n"
            "Quarterly budget report,Alice,1000,Draft 1\n"
            ",HR,0,Blank first col\n"
            "Quarterly budget report,Bob,1000,Draft 2\n"
            "Quarterly budget review report,Carol,1000,Draft 3\n"
            "Customer onboarding started,Dave,0,Onboard\n"
            "Client account activation initiated,Eve,0,Activate\n"
            "Invoice total USD 100,Frank,100,Low\n"
            "Invoice total USD 500,Grace,500,High\n"
            "Database schema migration complete,Hank,0,Unique\n"
            "Annual compliance audit signed,Ivy,200,Signed 1\n"
            "Annual compliance audit signed,Jack,200,Signed 2\n"
        )
        dataset = parse_csv_bytes_with_dataset(csv_text.encode("utf-8"))

        # Embeddings aligned to the 10 matched records (row 1 is skipped from matching)
        # 0,2,3 -> Group 1 (cos(0,2)=1.0, cos(0,3)=0.88, cos(2,3)=0.88)
        # 4,5   -> Potential match (cos=0.71)
        # 6,7   -> Critical difference (cos=0.92, blocked by numeric_difference 100 != 500)
        # 8     -> Unique
        # 9,10  -> Group 2 (cos=1.0)
        v_g1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_g1_var = np.array([0.88, np.sqrt(1 - 0.88**2), 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_pot_a = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=float)
        v_pot_b = np.array([0.0, 0.0, 0.71, np.sqrt(1 - 0.71**2), 0.0, 0.0], dtype=float)
        v_crit_a = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=float)
        v_crit_b = np.array([0.0, 0.0, 0.0, 0.92 * 0 + np.sqrt(1 - 0.92**2), 0.92, 0.0], dtype=float)
        # Keep v_crit_b orthogonal to pot_b by using dim 1 or normalize cleanly:
        v_crit_a = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=float)
        v_crit_b = np.array([0.0, 0.0, 0.0, 0.0, 0.92, np.sqrt(1 - 0.92**2)], dtype=float)
        v_uniq = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        # Note: v_uniq shares dim 1 with v_g1_var (dot = sqrt(1-0.88^2) ~ 0.47 < 0.60)
        # Make dim 6 for Group 2
        pad = lambda vec, extra: np.concatenate([vec, extra])
        embs = np.vstack([
            pad(v_g1, [0.0]),
            pad(v_g1, [0.0]),
            pad(v_g1_var, [0.0]),
            pad(v_pot_a, [0.0]),
            pad(v_pot_b, [0.0]),
            pad(v_crit_a, [0.0]),
            pad(v_crit_b, [0.0]),
            pad(v_uniq, [0.0]),
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        ])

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
        return dataset, result, plan

    def test_partition_integrity_no_missing_or_duplicated_identifiers(self):
        dataset, _, plan = self._build_sample_dataset_and_plan()

        self.assertEqual(len(plan.confirmed_groups), 2)
        # Group 1 has 3 records (row indices 0, 2, 3), Group 2 has 2 records (9, 10)
        self.assertEqual(plan.confirmed_groups[0].row_indices, (0, 2, 3))
        self.assertEqual(plan.confirmed_groups[1].row_indices, (9, 10))
        self.assertEqual(len(plan.confirmed_groups[0].pair_details), 3)

        self.assertEqual(len(plan.potential_matches), 1)
        self.assertEqual(plan.potential_matches[0].pair_key, (4, 5))

        self.assertEqual(len(plan.critical_differences), 1)
        self.assertEqual(plan.critical_differences[0].pair_key, (6, 7))
        self.assertEqual(
            plan.critical_differences[0].detected_signals[0]["signal_type"],
            "numeric_difference",
        )

        # Unique records: row 8 (analyzed unique) + row 1 (blank first column, retained by default)
        self.assertEqual(plan.analyzed_unique_row_indices, (8,))
        self.assertEqual(plan.unanalyzed_row_indices, (1,))
        self.assertEqual(plan.unique_row_indices, (1, 8))

        # Partition covers every single original CSV row index 0..10 exactly once
        all_partitioned = (
            list(plan.confirmed_row_indices)
            + list(plan.review_only_row_indices)
            + list(plan.unique_row_indices)
        )
        self.assertEqual(len(all_partitioned), dataset.total_rows)
        self.assertEqual(sorted(all_partitioned), list(range(dataset.total_rows)))

    def test_confirmed_group_decisions_and_never_auto_selected(self):
        _, _, plan = self._build_sample_dataset_and_plan()
        state = create_empty_review_decisions(run_id=1)

        # Initial progress: 0 resolved, nothing auto-selected
        progress = compute_review_progress(plan, state)
        self.assertEqual(progress.total_groups, 2)
        self.assertEqual(progress.resolved_groups, 0)
        self.assertEqual(progress.remaining_groups, 2)
        self.assertEqual(progress.total_decisions_required, 4)
        self.assertEqual(progress.remaining_decisions, 4)

        grp3 = plan.confirmed_groups[0]  # (0, 2, 3)
        grp2 = plan.confirmed_groups[1]  # (9, 10)

        # Setting keep_one without choosing a record stays unresolved
        set_confirmed_group_decision(state, grp3.row_indices, GROUP_ACTION_KEEP_ONE, ())
        self.assertFalse(is_confirmed_group_resolved(get_confirmed_group_decision(state, grp3.row_indices)))

        # Keep one record
        set_confirmed_group_decision(state, grp3.row_indices, GROUP_ACTION_KEEP_ONE, (2,))
        dec3 = get_confirmed_group_decision(state, grp3.row_indices)
        self.assertTrue(is_confirmed_group_resolved(dec3))
        self.assertEqual(dec3["kept_row_indices"], (2,))

        # Keep multiple selected records (with duplicate/out-of-group IDs sanitized)
        set_confirmed_group_decision(state, grp3.row_indices, GROUP_ACTION_KEEP_MULTIPLE, (3, 0, 3, 99))
        dec3 = get_confirmed_group_decision(state, grp3.row_indices)
        self.assertTrue(is_confirmed_group_resolved(dec3))
        self.assertEqual(dec3["kept_row_indices"], (0, 3))

        # Keep all records
        set_confirmed_group_decision(state, grp2.row_indices, GROUP_ACTION_KEEP_ALL)
        dec2 = get_confirmed_group_decision(state, grp2.row_indices)
        self.assertTrue(is_confirmed_group_resolved(dec2))
        self.assertEqual(dec2["kept_row_indices"], (9, 10))

        # Mark group as not duplicates (retains all records as distinct)
        set_confirmed_group_decision(state, grp2.row_indices, GROUP_ACTION_NOT_DUPLICATES)
        dec2 = get_confirmed_group_decision(state, grp2.row_indices)
        self.assertTrue(is_confirmed_group_resolved(dec2))
        self.assertEqual(dec2["kept_row_indices"], (9, 10))

        progress_after_groups = compute_review_progress(plan, state)
        self.assertEqual(progress_after_groups.resolved_groups, 2)
        self.assertEqual(progress_after_groups.remaining_groups, 0)
        self.assertEqual(progress_after_groups.remaining_decisions, 2)

    def test_potential_matches_and_critical_differences_decisions(self):
        _, _, plan = self._build_sample_dataset_and_plan()
        state = create_empty_review_decisions(run_id=1)

        pot = plan.potential_matches[0]
        crit = plan.critical_differences[0]

        # Defaults: leave_for_later and pending (never auto-grouped or auto-merged)
        self.assertFalse(is_potential_match_resolved(get_potential_match_decision(state, pot.row_index_a, pot.row_index_b)))
        self.assertFalse(is_critical_difference_resolved(get_critical_difference_decision(state, crit.row_index_a, crit.row_index_b)))

        # Potential match: confirm as duplicates, reject match, leave for later
        set_potential_match_decision(state, pot.row_index_a, pot.row_index_b, POTENTIAL_DECISION_CONFIRM, (pot.row_index_a,))
        self.assertTrue(is_potential_match_resolved(get_potential_match_decision(state, pot.row_index_a, pot.row_index_b)))
        set_potential_match_decision(state, pot.row_index_a, pot.row_index_b, POTENTIAL_DECISION_REJECT)
        self.assertEqual(get_potential_match_decision(state, pot.row_index_a, pot.row_index_b)["kept_row_indices"], (4, 5))
        set_potential_match_decision(state, pot.row_index_a, pot.row_index_b, POTENTIAL_DECISION_LATER)
        self.assertFalse(is_potential_match_resolved(get_potential_match_decision(state, pot.row_index_a, pot.row_index_b)))

        # Resolve potential match and critical conflict explicitly
        set_potential_match_decision(state, pot.row_index_a, pot.row_index_b, POTENTIAL_DECISION_CONFIRM, (pot.row_index_b,))
        for crit_choice, expected_kept in (
            (CRITICAL_DECISION_KEEP_BOTH, (6, 7)),
            (CRITICAL_DECISION_KEEP_A, (6,)),
            (CRITICAL_DECISION_KEEP_B, (7,)),
        ):
            set_critical_difference_decision(state, crit.row_index_a, crit.row_index_b, crit_choice)
            dec = get_critical_difference_decision(state, crit.row_index_a, crit.row_index_b)
            self.assertTrue(is_critical_difference_resolved(dec))
            self.assertEqual(dec["kept_row_indices"], expected_kept)

        # Re-checking run_id keeps decisions; changing run_id resets cleanly
        same_run = ensure_review_decisions_for_run(state, run_id=1)
        self.assertEqual(len(same_run["critical_differences"]), 1)
        new_run = ensure_review_decisions_for_run(state, run_id=2)
        self.assertEqual(new_run["critical_differences"], {})

    def test_csv_row_card_html_escapes_untrusted_values(self):
        csv_bytes = 'Summary,Notes\n"<script>alert(1)</script>",\n'.encode("utf-8")
        dataset = parse_csv_bytes_with_dataset(csv_bytes)
        card = clean_html_for_markdown(
            build_csv_row_card_html(dataset.rows[0], dataset.headers, status_text="<b>Pending</b>")
        )
        self.assertIn("Record #1", card)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", card)
        self.assertIn("(empty)", card)
        self.assertNotIn("<script>", card)


class TestLiveAppCsvReviewWorkflow(unittest.TestCase):
    """End-to-end AppTest verifying live CSV review UI, decisions, and persistence across navigation."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_live_csv_review_decisions_and_persistence_across_reruns_and_navigation(self):
        class FakeUpload:
            def __init__(self, name, payload):
                self.name = name
                self._payload = payload
                self.size = len(payload)

            def getvalue(self):
                return self._payload

        csv_payload = (
            "Summary,Owner,Amount\n"
            "Quarterly budget report,Alice,1000\n"
            "Quarterly budget report,Bob,1200\n"
            "Quarterly budget summary report,Carol,1300\n"
            "Customer onboarding started,Dave,0\n"
            "Client account activation initiated,Eve,0\n"
            "Annual salary USD 100,Frank,100\n"
            "Annual salary USD 500,Grace,500\n"
            "Database schema migration,Hank,0\n"
        ).encode("utf-8")
        csv_upload = FakeUpload("review_test.csv", csv_payload)

        v_g1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_g1_var = np.array([0.89, np.sqrt(1 - 0.89**2), 0.0, 0.0, 0.0, 0.0], dtype=float)
        v_pot_a = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=float)
        v_pot_b = np.array([0.0, 0.0, 0.72, np.sqrt(1 - 0.72**2), 0.0, 0.0], dtype=float)
        v_crit_a = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=float)
        v_crit_b = np.array([0.0, 0.0, 0.0, 0.0, 0.93, np.sqrt(1 - 0.93**2)], dtype=float)
        v_uniq = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        embeddings = np.vstack([v_g1, v_g1, v_g1_var, v_pot_a, v_pot_b, v_crit_a, v_crit_b, v_uniq])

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
                # Workflow tabs: Confirmed Duplicates, Unique Records, Potential Matches, Critical Differences, Downloads
                self.assertEqual(len(at.tabs), 5)
                md = "\n".join(m.value for m in at.markdown)
                self.assertIn("Your analysis results", md)
                self.assertIn("0 of 1</strong> duplicate group(s) resolved", md)
                self.assertIn("<strong>3</strong> total decision(s) remaining", md)
                self.assertIn("Duplicate Group #1 (3 records)", md)
                self.assertIn("Record #1", md)
                self.assertIn("Record #2", md)
                self.assertIn("Record #3", md)
                self.assertIn("Unique Records", md)
                self.assertIn("Records without a confirmed duplicate match.", md)
                self.assertIn("Database schema migration", md)
                self.assertIn("Potential Match #1", md)
                self.assertIn("Critical Difference #1", md)
                self.assertIn("numeric_difference", md)

                # Never auto-selected initially
                decisions_init = at.session_state["csv_review_decisions"]
                self.assertEqual(decisions_init["groups"], {})
                self.assertEqual(decisions_init["potential_matches"], {})
                self.assertEqual(decisions_init["critical_differences"], {})

                # 1) Make 1-click decision to keep Record #2 in Group 1
                next(b for b in at.button if b.label == "Keep this record (#2)").click()
                at.run()
                self.assertEqual(list(at.exception), [])
                self.assertEqual(
                    at.session_state["csv_review_decisions"]["groups"][(0, 1, 2)],
                    {"action": GROUP_ACTION_KEEP_ONE, "kept_row_indices": (1,)},
                )

                # 2) Switch Group 1 to Keep multiple selected records (Records #1 and #3)
                grp_radio = next(r for r in at.radio if r.label == "Decision for Duplicate Group #1")
                grp_radio.set_value(GROUP_ACTION_KEEP_MULTIPLE)
                at.run()
                cb1 = next(c for c in at.checkbox if c.label == "Keep Record #1")
                cb3 = next(c for c in at.checkbox if c.label == "Keep Record #3")
                cb1.set_value(True)
                cb3.set_value(True)
                at.run()
                self.assertEqual(
                    at.session_state["csv_review_decisions"]["groups"][(0, 1, 2)],
                    {"action": GROUP_ACTION_KEEP_MULTIPLE, "kept_row_indices": (0, 2)},
                )

                # 3) Confirm Potential Match #1 and Resolve Critical Difference #1 as Keep both separate
                pot_radio = next(r for r in at.radio if r.label == "Decision for Potential Match #1")
                pot_radio.set_value(POTENTIAL_DECISION_CONFIRM)
                at.run()
                crit_radio = next(r for r in at.radio if r.label == "Explicit decision for Critical Difference #1")
                crit_radio.set_value(CRITICAL_DECISION_KEEP_BOTH)
                at.run()

                md_resolved = "\n".join(m.value for m in at.markdown)
                self.assertIn("All Decisions Complete", md_resolved)

                # 4) Navigate to Downloads -> How It Works -> back to Analysis Results
                # Decisions must survive widget garbage collection across page transitions!
                next(b for b in at.button if b.label == "Download Reports").click()
                at.run()
                self.assertEqual(at.session_state["active_page"], "Downloads")
                next(b for b in at.button if b.label == "How It Works").click()
                at.run()
                self.assertEqual(at.session_state["active_page"], "How It Works")
                next(b for b in at.button if b.label == "Analysis Results").click()
                at.run()
                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.session_state["active_page"], "Analysis Results")

                persisted = at.session_state["csv_review_decisions"]
                self.assertEqual(
                    persisted["groups"][(0, 1, 2)],
                    {"action": GROUP_ACTION_KEEP_MULTIPLE, "kept_row_indices": (0, 2)},
                )
                self.assertEqual(
                    persisted["potential_matches"][(3, 4)]["decision"],
                    POTENTIAL_DECISION_CONFIRM,
                )
                self.assertEqual(
                    persisted["critical_differences"][(5, 6)],
                    {"decision": CRITICAL_DECISION_KEEP_BOTH, "kept_row_indices": (5, 6)},
                )
                md_after_nav = "\n".join(m.value for m in at.markdown)
                self.assertIn("All Decisions Complete", md_after_nav)
                self.assertIn("Resolved: Keep Records #1, #3", md_after_nav)

                # Downloads page shows validated CSV exports and reconciliation summary
                next(b for b in at.button if b.label == "Download Reports").click()
                at.run()
                dl_md = "\n".join(m.value for m in at.markdown)
                self.assertIn("Cleaned Dataset", dl_md)
                self.assertIn("Excluded Records", dl_md)
                self.assertIn("Reconciliation Status:", dl_md)

    def test_keep_one_radio_keep_all_not_duplicates_reject_potential_and_real_model_csv(self):
        from model_utils import DEFAULT_MODEL_NAME, ModelLoadError, load_sentence_transformer

        class FakeUpload:
            def __init__(self, name, payload):
                self.name = name
                self._payload = payload
                self.size = len(payload)

            def getvalue(self):
                return self._payload

        try:
            real_model = load_sentence_transformer(
                DEFAULT_MODEL_NAME,
                model_cls=lambda name, local_files_only=False: __import__(
                    "sentence_transformers"
                ).SentenceTransformer(name, local_files_only=True),
            )
        except ModelLoadError:
            self.skipTest(f"{DEFAULT_MODEL_NAME} is not cached locally for live CSV review test.")

        csv_payload = (
            "Text,Category,Amount\n"
            "The weather is very sunny and warm today.,Weather,10\n"
            '"It is extremely bright, sunny, and warm outside.",Weather,10\n'
            "Annual server maintenance fee USD 100.,Billing,100\n"
            "Annual server maintenance fee USD 500.,Billing,500\n"
            "PostgreSQL index vacuum completed.,Database,0\n"
        ).encode("utf-8")
        csv_upload = FakeUpload("live_real_model.csv", csv_payload)

        with patch("model_utils.SentenceTransformer", return_value=real_model):
            with patch("streamlit.file_uploader", return_value=csv_upload):
                at = AppTest.from_file(APP_PATH, default_timeout=60)
                at.run()
                at.session_state["_w_csv_file"] = csv_upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()

                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.session_state["active_page"], "Analysis Results")
                md = "\n".join(m.value for m in at.markdown)
                self.assertIn("Duplicate Group #1 (2 records)", md)
                self.assertIn("PostgreSQL index vacuum completed.", md)
                self.assertIn("Critical Difference #1", md)
                self.assertIn("numeric_difference", md)

                # Switch Group 1 to Keep one record via radio -> no record is auto-selected
                grp_radio = next(r for r in at.radio if r.label == "Decision for Duplicate Group #1")
                grp_radio.set_value(GROUP_ACTION_KEEP_ONE)
                at.run()
                self.assertEqual(
                    at.session_state["csv_review_decisions"]["groups"][(0, 1)],
                    {"action": GROUP_ACTION_KEEP_ONE, "kept_row_indices": ()},
                )
                one_radio = next(
                    r for r in at.radio if r.label == "Select the one record to keep in Group #1"
                )
                self.assertIsNone(one_radio.value)
                one_radio.set_value(0)
                at.run()
                self.assertEqual(
                    at.session_state["csv_review_decisions"]["groups"][(0, 1)],
                    {"action": GROUP_ACTION_KEEP_ONE, "kept_row_indices": (0,)},
                )

                # Switch to Keep all records, then Mark as not duplicates
                grp_radio = next(r for r in at.radio if r.label == "Decision for Duplicate Group #1")
                grp_radio.set_value(GROUP_ACTION_KEEP_ALL)
                at.run()
                self.assertEqual(
                    at.session_state["csv_review_decisions"]["groups"][(0, 1)],
                    {"action": GROUP_ACTION_KEEP_ALL, "kept_row_indices": (0, 1)},
                )

                grp_radio = next(r for r in at.radio if r.label == "Decision for Duplicate Group #1")
                grp_radio.set_value(GROUP_ACTION_NOT_DUPLICATES)
                at.run()
                self.assertEqual(
                    at.session_state["csv_review_decisions"]["groups"][(0, 1)],
                    {"action": GROUP_ACTION_NOT_DUPLICATES, "kept_row_indices": (0, 1)},
                )

                # Resolve Critical Difference explicitly (keep Record #3 only)
                crit_radio = next(
                    r for r in at.radio if r.label == "Explicit decision for Critical Difference #1"
                )
                crit_radio.set_value(CRITICAL_DECISION_KEEP_A)
                at.run()
                self.assertEqual(
                    at.session_state["csv_review_decisions"]["critical_differences"][(2, 3)],
                    {"decision": CRITICAL_DECISION_KEEP_A, "kept_row_indices": (2,)},
                )


if __name__ == "__main__":
    unittest.main()
