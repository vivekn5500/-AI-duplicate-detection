"""Focused tests for T-20A complete original CSV dataset preservation."""

from dataclasses import FrozenInstanceError
import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from export_utils import (
    build_csv_record_row_mapping,
    build_duplicate_records_report,
    build_preserved_csv_dataframe,
    dataframe_to_csv_bytes,
    export_preserved_csv_bytes,
)
from model_utils import DEFAULT_MODEL_NAME
from pipeline_utils import compute_connected_clusters, run_analysis_pipeline
from text_utils import clean_text
from upload_utils import (
    CsvDataset,
    CsvRowRecord,
    parse_csv_bytes,
    parse_csv_bytes_with_dataset,
)

APP_PATH = str(REPO_ROOT / "app.py")


class TestCsvDatasetPreservation(unittest.TestCase):
    """Verify complete CSV headers, cells, row order, quoting, and Unicode preservation."""

    def test_multicolumn_csv_with_duplicates_differing_in_other_columns(self):
        csv_text = (
            "Record_Text,Account_ID,Department,Amount,Status\n"
            "  Invoice #101 for Acme Corp  ,ACC-001,Finance,001200,Pending\n"
            "Quarterly server backup log,ACC-002,Infrastructure,000000,Complete\n"
            "Invoice #101 for Acme Corp,ACC-009,Procurement,001450,Approved\n"
        )
        raw_bytes = csv_text.encode("utf-8")

        dataset = parse_csv_bytes_with_dataset(raw_bytes)
        self.assertIsInstance(dataset, CsvDataset)
        self.assertEqual(
            dataset.headers,
            ("Record_Text", "Account_ID", "Department", "Amount", "Status"),
        )
        self.assertEqual(dataset.total_rows, 3)
        self.assertEqual(dataset.column_count, 5)
        self.assertEqual(
            list(dataset.records),
            [
                "Invoice #101 for Acme Corp",
                "Quarterly server backup log",
                "Invoice #101 for Acme Corp",
            ],
        )
        self.assertEqual(parse_csv_bytes(raw_bytes), list(dataset.records))
        self.assertEqual(dataset.record_row_indices, (0, 1, 2))

        # Exact raw first-column whitespace and leading-zero cells in other columns preserved
        self.assertEqual(
            dataset.rows[0].cells,
            ("  Invoice #101 for Acme Corp  ", "ACC-001", "Finance", "001200", "Pending"),
        )
        self.assertEqual(
            dataset.rows[2].cells,
            ("Invoice #101 for Acme Corp", "ACC-009", "Procurement", "001450", "Approved"),
        )

    def test_empty_cells_and_na_like_strings_preserved_without_nan_coercion(self):
        csv_text = (
            "title,owner,code,flag\n"
            "Alpha record,,00123,NA\n"
            ",Bob,null,true\n"
            "Beta record,   ,None,false\n"
        )
        dataset = parse_csv_bytes_with_dataset(csv_text.encode("utf-8"))

        self.assertEqual(dataset.total_rows, 3)
        self.assertEqual(list(dataset.records), ["Alpha record", "Beta record"])
        self.assertEqual(dataset.record_row_indices, (0, 2))

        self.assertEqual(dataset.rows[0].cells, ("Alpha record", "", "00123", "NA"))
        self.assertTrue(dataset.rows[0].is_matched)
        self.assertEqual(dataset.rows[1].cells, ("", "Bob", "null", "true"))
        self.assertFalse(dataset.rows[1].is_matched)
        self.assertEqual(dataset.rows[2].cells, ("Beta record", "   ", "None", "false"))
        self.assertTrue(dataset.rows[2].is_matched)

    def test_quoted_commas_quotation_marks_and_delimiters_preserved(self):
        csv_text = (
            'description,vendor,notes\n'
            '"Acme, Inc. quarterly renewal","He said ""Hello, World!""",row1\n'
            '"Line 1\nLine 2","Quote ""inside"" cell","a, b, c"\n'
        )
        dataset = parse_csv_bytes_with_dataset(csv_text.encode("utf-8"))

        self.assertEqual(dataset.delimiter, ",")
        self.assertEqual(
            dataset.rows[0].cells,
            ("Acme, Inc. quarterly renewal", 'He said "Hello, World!"', "row1"),
        )
        self.assertEqual(
            dataset.rows[1].cells,
            ("Line 1\nLine 2", 'Quote "inside" cell', "a, b, c"),
        )

        # Semicolon-delimited CSV preserved with its delimiter; single-column CSV with ';' kept intact
        semi_csv = "name;city;notes\nAlice;Pune;First\nBob;Mumbai;Second\n".encode("utf-8")
        semi_dataset = parse_csv_bytes_with_dataset(semi_csv)
        self.assertEqual(semi_dataset.delimiter, ";")
        self.assertEqual(semi_dataset.headers, ("name", "city", "notes"))
        self.assertEqual(semi_dataset.rows[0].cells, ("Alice", "Pune", "First"))

        single_col_semi = "text\nOrder #1; urgent\nOrder #2; normal\n".encode("utf-8")
        single_dataset = parse_csv_bytes_with_dataset(single_col_semi)
        self.assertEqual(single_dataset.delimiter, ",")
        self.assertEqual(list(single_dataset.records), ["Order #1; urgent", "Order #2; normal"])

    def test_unicode_hindi_marathi_and_bom_preserved(self):
        csv_text = (
            "\ufeffसंदेश,शहर,टिप्पणी\n"
            "आज मौसम बहुत सुहावना है।,पुणे,दर्\u200dया किनारा\n"
            "आज हवामान खूप छान आहे!,मुंबई,खाते १२३४\n"
        )
        dataset = parse_csv_bytes_with_dataset(csv_text.encode("utf-8"))

        self.assertEqual(dataset.headers, ("संदेश", "शहर", "टिप्पणी"))
        self.assertEqual(
            dataset.rows[0].cells,
            ("आज मौसम बहुत सुहावना है।", "पुणे", "दर्\u200dया किनारा"),
        )
        self.assertEqual(
            dataset.rows[1].cells,
            ("आज हवामान खूप छान आहे!", "मुंबई", "खाते १२३४"),
        )
        self.assertEqual(
            list(dataset.records),
            ["आज मौसम बहुत सुहावना है।", "आज हवामान खूप छान आहे!"],
        )

    def test_original_row_order_record_numbers_and_immutability_across_pipeline(self):
        csv_text = (
            "Item,Owner,Amount\n"
            "  Alpha Contract  ,Alice,100\n"
            ",Blank First Col,200\n"
            "---,Punct Only,300\n"
            "Alpha Contract,Bob,999\n"
        )
        dataset = parse_csv_bytes_with_dataset(csv_text.encode("utf-8"))
        snapshot_headers = tuple(dataset.headers)
        snapshot_rows = [(r.row_index, r.record_number, r.cells) for r in dataset.rows]

        # Immutable dataclasses reject in-place edits
        with self.assertRaises(FrozenInstanceError):
            dataset.headers = ("Other",)
        with self.assertRaises(FrozenInstanceError):
            dataset.rows[0].cells = ("Mutated",)

        embeddings = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float)
        result = run_analysis_pipeline(
            records=list(dataset.records),
            translate_fn=lambda text: text.upper(),
            clean_fn=clean_text,
            encode_fn=lambda texts: embeddings,
            similarity_fn=cosine_similarity,
            keyword_fn=lambda t: [t.split()[0]],
            source_record_indices=dataset.record_row_indices,
        )

        # Cleaned text lowercased & translation uppercased, yet original dataset untouched
        self.assertEqual(result["cleaned_data"], ["alpha contract", "alpha contract"])
        self.assertEqual(dataset.headers, snapshot_headers)
        self.assertEqual(
            [(r.row_index, r.record_number, r.cells) for r in dataset.rows],
            snapshot_rows,
        )

        # Row 2 (blank first col) and Row 3 (punctuation-only '---') skipped -> surviving rows are #1 and #4
        self.assertEqual(result["record_indices"], [0, 3])
        row_map = build_csv_record_row_mapping(dataset, result["record_indices"])
        self.assertEqual(row_map[0].record_number, 1)
        self.assertEqual(row_map[0].cells, ("  Alpha Contract  ", "Alice", "100"))
        self.assertEqual(row_map[1].record_number, 4)
        self.assertEqual(row_map[1].cells, ("Alpha Contract", "Bob", "999"))

        groups = compute_connected_clusters(result["hybrid_matrix"], threshold=0.75)
        self.assertEqual(groups, [[0, 1]])

        df_dups = build_duplicate_records_report(
            result["original_data"],
            groups,
            [(0, 1, 1.0)],
            result["similarity_matrix"],
            record_indices=result["record_indices"],
            source_name="contracts.csv",
        )
        parsed_report = pd.read_csv(io.BytesIO(dataframe_to_csv_bytes(df_dups)))
        self.assertEqual(int(parsed_report.iloc[0]["Record_A_Number"]), 1)
        self.assertEqual(int(parsed_report.iloc[0]["Record_B_Number"]), 4)

    def test_csv_parsing_and_export_round_trip_integrity(self):
        csv_text = (
            "Record,,Record\n"
            '"Alpha, ""One""",  ,00123\n'
            ",Only Middle,NA\n"
            '"आज हवामान खूप छान आहे!","पुणे, भारत","दर्\u200dया"\n'
            "Alpha,One,999\n"
        )
        original_dataset = parse_csv_bytes_with_dataset(csv_text.encode("utf-8"))

        exported_df = build_preserved_csv_dataframe(original_dataset)
        exported_df.iloc[0, 1] = "MUTATED_IN_COPY"
        # Mutating exported DataFrame does not mutate preserved dataset
        self.assertEqual(original_dataset.rows[0].cells[1], "  ")

        exported_bytes = export_preserved_csv_bytes(original_dataset)
        round_tripped = parse_csv_bytes_with_dataset(exported_bytes)

        self.assertEqual(round_tripped.headers, original_dataset.headers)
        self.assertEqual(round_tripped.delimiter, original_dataset.delimiter)
        self.assertEqual(round_tripped.records, original_dataset.records)
        self.assertEqual(round_tripped.record_row_indices, original_dataset.record_row_indices)
        self.assertEqual(
            [r.cells for r in round_tripped.rows],
            [r.cells for r in original_dataset.rows],
        )
        self.assertEqual(
            [r.record_number for r in round_tripped.rows],
            [r.record_number for r in original_dataset.rows],
        )


class TestAppCsvPreservationAndWorkflowIsolation(unittest.TestCase):
    """AppTest verifying CSV preservation in session state alongside Manual and PDF workflows."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_csv_workflow_preserves_complete_dataset_and_manual_pdf_clear_it(self):
        class FakeUpload:
            def __init__(self, name, payload):
                self.name = name
                self._payload = payload
                self.size = len(payload)

            def getvalue(self):
                return self._payload

        csv_payload = (
            'Record_Text,Department,Notes\n'
            '"  Invoice #101, Acme  ",Finance,"Quoted ""first"""\n'
            ',HR,"Blank first col row"\n'
            '"---",Legal,"Punctuation only"\n'
            '"Invoice #101, Acme",Procurement,"Different dept"\n'
            'आज हवामान खूप छान आहे!,Marathi,"Unicode row"\n'
        ).encode("utf-8")
        csv_upload = FakeUpload("multi_col_test.csv", csv_payload)

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "PDF entry one\nPDF entry one")
        pdf_upload = FakeUpload("sample.pdf", doc.tobytes())

        csv_embeddings = np.array(
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        two_embeddings = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float)

        class FakeModel:
            def encode(self, texts):
                if len(texts) == 3:
                    return csv_embeddings
                return two_embeddings

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            # 1) CSV workflow preserves complete original dataset + exact record numbers
            with patch("streamlit.file_uploader", return_value=csv_upload):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                self.assertAlmostEqual(at.session_state["threshold"], 0.75)
                self.assertEqual(DEFAULT_MODEL_NAME, "paraphrase-multilingual-MiniLM-L12-v2")

                at.session_state["_w_csv_file"] = csv_upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()

                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.session_state["active_page"], "Analysis Results")
                preserved = at.session_state["csv_dataset"]
                self.assertIsNotNone(preserved)
                self.assertEqual(preserved.headers, ("Record_Text", "Department", "Notes"))
                self.assertEqual(preserved.total_rows, 5)
                self.assertEqual(
                    preserved.rows[1].cells,
                    ("", "HR", "Blank first col row"),
                )
                self.assertEqual(
                    preserved.rows[3].cells,
                    ("Invoice #101, Acme", "Procurement", "Different dept"),
                )
                self.assertEqual(
                    preserved.rows[4].cells,
                    ("आज हवामान खूप छान आहे!", "Marathi", "Unicode row"),
                )
                # Row 2 (blank) and Row 3 ('---') skipped -> surviving records map to CSV rows 1, 4, 5 (0-based 0, 3, 4)
                self.assertEqual(at.session_state["record_indices"], [0, 3, 4])

                results_md = "\n".join(m.value for m in at.markdown)
                self.assertIn("(Record #1)", results_md)
                self.assertIn("(Record #4)", results_md)

            # 2) Switching to Manual Text clears csv_dataset and preserves Manual workflow
            next(b for b in at.button if b.label == "DupDetector AI").click()
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value("Manual alpha\nManual alpha")
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()
            self.assertEqual(list(at.exception), [])
            self.assertIsNone(at.session_state["csv_dataset"])
            self.assertEqual(at.session_state["record_indices"], [0, 1])

            # 3) Switching to PDF Document keeps csv_dataset=None and preserves PDF workflow
            with patch("streamlit.file_uploader", return_value=pdf_upload):
                next(b for b in at.button if b.label == "DupDetector AI").click()
                at.run()
                at.radio[0].set_value("PDF Document")
                at.run()
                at.session_state["_w_pdf_file"] = pdf_upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()
                self.assertEqual(list(at.exception), [])
                self.assertIsNone(at.session_state["csv_dataset"])
                self.assertEqual(at.session_state["input_source_name"], "sample.pdf")
                self.assertEqual(at.session_state["record_indices"], [0, 1])


if __name__ == "__main__":
    unittest.main()
