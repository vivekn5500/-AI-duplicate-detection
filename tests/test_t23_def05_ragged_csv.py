"""Focused regression tests for T-23 DEF-05: Ragged CSV headers & extra cell preservation."""

import csv
import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

PROJECT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = str(PROJECT_DIR / "app.py")

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from export_utils import generate_validated_csv_export_bundle
from html_utils import build_csv_row_card_html, format_csv_column_label
from review_utils import build_csv_review_plan, create_empty_review_decisions
from upload_utils import parse_csv_bytes_with_dataset


class _FakeUpload:
    def __init__(self, name, payload):
        self.name = name
        self._payload = payload
        self.size = len(payload)

    def getvalue(self):
        return self._payload


class TestDef05RaggedCsvHeaders(unittest.TestCase):
    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(PROJECT_DIR)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_ragged_csv_preserves_original_headers_extra_cells_and_exports(self):
        raw_csv = (
            "Item,Owner\n"
            "Standard two-column row,Alice\n"
            "Row with extra columns beyond header,Bob,Extra1,Extra2\n"
        ).encode("utf-8")
        ds = parse_csv_bytes_with_dataset(raw_csv)

        self.assertEqual(ds.original_column_count, 2)
        self.assertEqual(ds.original_headers, ("Item", "Owner"))
        self.assertTrue(ds.has_extra_columns)
        self.assertEqual(ds.extra_column_count, 2)
        self.assertEqual(ds.column_count, 4)
        self.assertEqual(ds.rows[0].cells, ("Standard two-column row", "Alice", "", ""))
        self.assertEqual(ds.rows[1].cells, ("Row with extra columns beyond header", "Bob", "Extra1", "Extra2"))

        # Synthetic display labels distinguish extra ragged fields vs empty original headers
        self.assertEqual(format_csv_column_label(ds.headers, 0, ds.original_column_count), ("Item", False))
        self.assertEqual(format_csv_column_label(("Name", "", "Notes"), 1, 3), ("Column 2 (empty header)", True))
        self.assertEqual(format_csv_column_label(ds.headers, 2, ds.original_column_count), ("Extra field 3 (no header)", True))

        card_html = build_csv_row_card_html(
            ds.rows[1],
            ds.headers,
            original_column_count=ds.original_column_count,
        )
        self.assertIn("Extra field 3 (no header)", card_html)
        self.assertIn("Extra1", card_html)
        self.assertIn("Extra2", card_html)

        # Export preserves original headers + empty trailing header slots (no fabricated display names in CSV)
        plan = build_csv_review_plan(
            csv_dataset=ds,
            record_indices=[0, 1],
            groups=[],
            raw_similarity_matrix=np.eye(2),
            similarity_matrix=np.eye(2),
        )
        bundle = generate_validated_csv_export_bundle(
            csv_dataset=ds,
            review_plan=plan,
            decisions_state=create_empty_review_decisions(),
            total_matches=0,
            threshold=0.75,
            source_name="ragged.csv",
        )
        cleaned_rows = list(csv.reader(io.StringIO(bundle.cleaned_csv_bytes.decode("utf-8-sig"))))
        self.assertEqual(cleaned_rows[0], ["Item", "Owner", "", ""])
        self.assertEqual(cleaned_rows[1], ["Standard two-column row", "Alice", "", ""])
        self.assertEqual(cleaned_rows[2], ["Row with extra columns beyond header", "Bob", "Extra1", "Extra2"])

    def test_app_ui_does_not_claim_synthetic_headers_existed_in_source(self):
        raw_csv = (
            "Item,Owner\n"
            "Standard two-column row,Alice\n"
            "Row with extra columns beyond header,Bob,Extra1,Extra2\n"
        ).encode("utf-8")
        upload = _FakeUpload("ragged_ui.csv", raw_csv)
        embs = np.array([[1.0, 0.0], [0.71, np.sqrt(1 - 0.71**2)]], dtype=float)

        class FakeModel:
            def encode(self, texts):
                return embs

        with patch("model_utils.SentenceTransformer", return_value=FakeModel()):
            with patch("streamlit.file_uploader", return_value=upload):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                up_md = "\n".join(m.value for m in at.markdown)
                self.assertIn("2 header col(s) (+2 extra field col(s))", up_md)
                self.assertTrue(any("more fields than the header row" in i.value for i in at.info))

                at.session_state["_w_csv_file"] = upload
                next(b for b in at.button if b.label == "Find Duplicates").click()
                at.run()
                self.assertEqual(list(at.exception), [])

                res_md = "\n".join(m.value for m in at.markdown)
                self.assertNotIn("4 column(s) preserved unchanged", res_md)
                self.assertIn("2 header col(s)", res_md)
                self.assertIn("+2 extra field col(s) preserved", res_md)
                self.assertIn("Extra field 3 (no header)", res_md)
                self.assertIn("Extra field 4 (no header)", res_md)


if __name__ == "__main__":
    unittest.main()
