"""Focused unit tests for T-10D resource exhaustion and DoS protection."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import fitz

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline_utils import run_analysis_pipeline, validate_records_for_analysis
from upload_utils import (
    MAX_PDF_PAGES,
    MAX_RECORDS,
    MAX_UPLOAD_SIZE_BYTES,
    UploadValidationError,
    parse_csv_bytes,
    parse_manual_records,
    parse_pdf_bytes,
    read_uploaded_file_bytes,
)


def make_pdf_bytes(page_texts):
    """Create a synthetic in-memory PDF with one text block per page."""
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    return doc.tobytes()


class TestManualFeedLimits(unittest.TestCase):
    """Verify MAX_RECORDS enforcement on Manual Feed input."""

    def test_manual_feed_accepts_exactly_1000_records(self):
        text = "\n".join(f"Manual record {i}" for i in range(MAX_RECORDS))
        records = parse_manual_records(text)
        self.assertEqual(len(records), MAX_RECORDS)
        self.assertEqual(records[0], "Manual record 0")
        self.assertEqual(records[-1], f"Manual record {MAX_RECORDS - 1}")

    def test_manual_feed_rejects_1001_records_without_truncation(self):
        text = "\n".join(f"Manual record {i}" for i in range(MAX_RECORDS + 1))
        with self.assertRaises(UploadValidationError) as ctx:
            parse_manual_records(text)
        self.assertIn(str(MAX_RECORDS), str(ctx.exception))

    def test_manual_feed_ignores_blank_lines_before_counting(self):
        lines = [f"Record {i}" for i in range(MAX_RECORDS)] + ["", "   ", "\t"]
        records = parse_manual_records("\n".join(lines))
        self.assertEqual(len(records), MAX_RECORDS)


class TestUploadLimitsAndPreReadChecks(unittest.TestCase):
    """Verify file size, PDF page count, and CSV/PDF record limits."""

    def test_file_size_checked_before_reading_uploaded_file(self):
        oversized_file = Mock()
        oversized_file.size = MAX_UPLOAD_SIZE_BYTES + 1
        oversized_file.getvalue.side_effect = AssertionError("getvalue() must not be called")
        oversized_file.read.side_effect = AssertionError("read() must not be called")

        with self.assertRaises(UploadValidationError) as ctx:
            read_uploaded_file_bytes(oversized_file, "CSV")
        self.assertIn("10 MB", str(ctx.exception))
        oversized_file.getvalue.assert_not_called()
        oversized_file.read.assert_not_called()

    def test_csv_accepts_1000_and_rejects_1001_records(self):
        rows_ok = "\n".join(f"Row {i}" for i in range(MAX_RECORDS))
        self.assertEqual(len(parse_csv_bytes(f"text\n{rows_ok}\n".encode("utf-8"))), MAX_RECORDS)

        rows_too_many = "\n".join(f"Row {i}" for i in range(MAX_RECORDS + 1))
        with self.assertRaises(UploadValidationError):
            parse_csv_bytes(f"text\n{rows_too_many}\n".encode("utf-8"))

    def test_pdf_page_count_checked_before_page_extraction(self):
        mock_pdf = Mock()
        mock_pdf.is_encrypted = False
        mock_pdf.needs_pass = False
        mock_pdf.page_count = MAX_PDF_PAGES + 1
        mock_pdf.__enter__ = Mock(return_value=mock_pdf)
        mock_pdf.__exit__ = Mock(return_value=False)
        mock_pdf.__iter__ = Mock(
            side_effect=AssertionError("Pages must not be iterated past MAX_PDF_PAGES")
        )

        with patch("upload_utils.fitz.open", return_value=mock_pdf):
            with self.assertRaises(UploadValidationError) as ctx:
                parse_pdf_bytes(b"%PDF-1.4\nfake")
        self.assertIn(str(MAX_PDF_PAGES), str(ctx.exception))
        mock_pdf.__iter__.assert_not_called()

    def test_pdf_accepts_1000_and_rejects_1001_records(self):
        pages_ok = [
            "\n".join(f"P{p} L{l}" for l in range(25))
            for p in range(40)
        ]  # 40 * 25 = 1000
        self.assertEqual(len(parse_pdf_bytes(make_pdf_bytes(pages_ok))), MAX_RECORDS)

        pages_over = [
            "\n".join(f"P{p} L{l}" for l in range(25))
            for p in range(41)
        ]  # 41 * 25 = 1025 > 1000
        with self.assertRaises(UploadValidationError):
            parse_pdf_bytes(make_pdf_bytes(pages_over))


class TestPipelineDefensiveValidation(unittest.TestCase):
    """Verify analysis entry point enforces MAX_RECORDS before expensive steps."""

    def test_pipeline_rejects_1001_records_before_translation_or_embeddings(self):
        excessive_records = [f"Record {i}" for i in range(MAX_RECORDS + 1)]
        translate_fn = Mock(side_effect=AssertionError("translate_fn must not be called"))
        clean_fn = Mock(side_effect=AssertionError("clean_fn must not be called"))
        encode_fn = Mock(side_effect=AssertionError("encode_fn must not be called"))
        similarity_fn = Mock(side_effect=AssertionError("similarity_fn must not be called"))
        keyword_fn = Mock(side_effect=AssertionError("keyword_fn must not be called"))
        progress_cb = Mock()

        with self.assertRaises(UploadValidationError) as ctx:
            run_analysis_pipeline(
                records=excessive_records,
                translate_fn=translate_fn,
                clean_fn=clean_fn,
                encode_fn=encode_fn,
                similarity_fn=similarity_fn,
                keyword_fn=keyword_fn,
                progress_callback=progress_cb,
            )

        self.assertIn(str(MAX_RECORDS), str(ctx.exception))
        translate_fn.assert_not_called()
        clean_fn.assert_not_called()
        encode_fn.assert_not_called()
        similarity_fn.assert_not_called()
        keyword_fn.assert_not_called()
        progress_cb.assert_not_called()

    def test_validate_records_for_analysis_rejects_empty(self):
        with self.assertRaises(UploadValidationError):
            validate_records_for_analysis([])

    def test_pipeline_executes_normally_within_limit(self):
        records = ["First text", "Second text", "First text"]
        translate_fn = Mock(side_effect=lambda x: x)
        clean_fn = Mock(side_effect=lambda x: x.lower())
        encode_fn = Mock(return_value=[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        similarity_fn = Mock(
            return_value=[
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
            ]
        )
        keyword_fn = Mock(side_effect=lambda text: [text.split()[0]])

        result = run_analysis_pipeline(
            records=records,
            translate_fn=translate_fn,
            clean_fn=clean_fn,
            encode_fn=encode_fn,
            similarity_fn=similarity_fn,
            keyword_fn=keyword_fn,
        )

        self.assertEqual(result["original_data"], ["First text", "Second text", "First text"])
        self.assertEqual(result["cleaned_data"], ["first text", "second text", "first text"])
        self.assertEqual(result["record_indices"], [0, 1, 2])
        self.assertEqual(result["keywords"], {0: ["first"], 1: ["second"], 2: ["first"]})
        self.assertEqual(translate_fn.call_count, 3)
        self.assertEqual(keyword_fn.call_count, 2)
        encode_fn.assert_called_once_with(["first text", "second text", "first text"])
        similarity_fn.assert_called_once()


class TestAppDosWiring(unittest.TestCase):
    """Verify app.py routes Manual Feed and analysis execution through validators."""

    def test_app_py_wires_manual_validation_and_pipeline_entry_point(self):
        source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("parse_manual_records(user_input)", source)
        self.assertIn("from pipeline_utils import run_analysis_pipeline", source)
        self.assertIn("result = run_analysis_pipeline(", source)


if __name__ == "__main__":
    unittest.main()
