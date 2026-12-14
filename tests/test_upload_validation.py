"""Focused unit tests for T-10C CSV/PDF upload validation and error handling."""

import io
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from upload_utils import (
    MAX_PDF_PAGES,
    MAX_RECORDS,
    MAX_UPLOAD_SIZE_BYTES,
    UploadValidationError,
    parse_csv_bytes,
    parse_pdf_bytes,
    parse_pdf_bytes_with_metadata,
    read_uploaded_file_bytes,
)


def make_pdf_bytes(page_texts=None, encrypted=False):
    """Create an in-memory PDF document using PyMuPDF."""
    page_texts = page_texts if page_texts is not None else ["Sample record"]
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if encrypted:
        return doc.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256,
            owner_pw="owner-secret",
            user_pw="user-secret",
        )
    return doc.tobytes()


class FakeUploadedFile(io.BytesIO):
    """Minimal Streamlit UploadedFile stand-in exposing .size and .getvalue()."""

    def __init__(self, payload, reported_size=None):
        super().__init__(payload)
        self.size = len(payload) if reported_size is None else reported_size


class TestCsvValidation(unittest.TestCase):
    """Test valid, boundary, malformed, and malicious CSV inputs."""

    def test_valid_csv_extracts_first_column(self):
        csv_bytes = (
            "record,notes\n"
            "  First record  ,extra\n"
            ",missing first col\n"
            "Second record,other\n"
        ).encode("utf-8")
        records = parse_csv_bytes(csv_bytes)
        self.assertEqual(records, ["First record", "Second record"])

    def test_utf8_bom_csv_supported(self):
        csv_bytes = "\ufefftext\nEl clima está muy soleado hoy.\nSunny weather.\n".encode("utf-8")
        records = parse_csv_bytes(csv_bytes)
        self.assertEqual(
            records,
            ["El clima está muy soleado hoy.", "Sunny weather."],
        )

    def test_empty_and_whitespace_csv_rejected(self):
        for payload in (b"", b"   \r\n  \n"):
            with self.assertRaises(UploadValidationError):
                parse_csv_bytes(payload)

    def test_oversized_csv_rejected_before_full_read(self):
        oversized = FakeUploadedFile(b"col\nrow\n", reported_size=MAX_UPLOAD_SIZE_BYTES + 1)
        with self.assertRaises(UploadValidationError) as ctx:
            read_uploaded_file_bytes(oversized, "CSV")
        self.assertIn("10 MB", str(ctx.exception))

        with self.assertRaises(UploadValidationError):
            parse_csv_bytes(b"a" * 1025, max_bytes=1024)

    def test_binary_and_non_utf8_csv_rejected(self):
        with self.assertRaises(UploadValidationError):
            parse_csv_bytes(b"col\nval\x00\x01\x02")
        with self.assertRaises(UploadValidationError):
            parse_csv_bytes(b"col\n\x01\x02\x03\n")
        with self.assertRaises(UploadValidationError):
            parse_csv_bytes(b"col\ncaf\xe9\n")  # Latin-1, invalid UTF-8

    def test_malformed_csv_rejected(self):
        malformed = b'col1,col2\n"unclosed quote,value\nnext,row\n'
        with self.assertRaises(UploadValidationError):
            parse_csv_bytes(malformed)

    def test_header_only_and_blank_first_column_rejected(self):
        with self.assertRaises(UploadValidationError):
            parse_csv_bytes(b"col1,col2\n")
        with self.assertRaises(UploadValidationError):
            parse_csv_bytes(b"col1,col2\n,only_col2\n   ,also_col2\n")

    def test_csv_below_at_and_above_10mb_limit(self):
        # Below 10 MB
        small_csv = b"record,notes\nAlpha item,note1\nBeta item,note2\n"
        self.assertEqual(parse_csv_bytes(small_csv), ["Alpha item", "Beta item"])

        # Exactly at 10 MB (10 * 1024 * 1024 bytes)
        prefix = b"record,notes\nFirst record,extra\nSecond record,"
        pad_len = MAX_UPLOAD_SIZE_BYTES - len(prefix) - 1
        exact_10mb_csv = prefix + (b"a" * pad_len) + b"\n"
        self.assertEqual(len(exact_10mb_csv), MAX_UPLOAD_SIZE_BYTES)
        self.assertEqual(
            parse_csv_bytes(exact_10mb_csv),
            ["First record", "Second record"],
        )

        # Above 10 MB (10 MB + 1 byte)
        over_10mb_csv = exact_10mb_csv + b" "
        self.assertEqual(len(over_10mb_csv), MAX_UPLOAD_SIZE_BYTES + 1)
        with self.assertRaises(UploadValidationError) as ctx:
            parse_csv_bytes(over_10mb_csv)
        self.assertIn("10 MB", str(ctx.exception))

        oversized_file = FakeUploadedFile(b"record\nAlpha\n", reported_size=MAX_UPLOAD_SIZE_BYTES + 1)
        with self.assertRaises(UploadValidationError) as ctx2:
            read_uploaded_file_bytes(oversized_file, "CSV")
        self.assertIn("10 MB", str(ctx2.exception))

    def test_zero_column_dataframe_rejected(self):
        with patch("upload_utils.pd.read_csv", return_value=pd.DataFrame()):
            with self.assertRaises(UploadValidationError) as ctx:
                parse_csv_bytes(b"placeholder\nvalue\n")
        self.assertIn("no columns", str(ctx.exception).lower())

    def test_csv_over_max_records_rejected_without_truncation(self):
        rows = "\n".join(f"Record {i}" for i in range(MAX_RECORDS + 1))
        csv_bytes = f"text\n{rows}\n".encode("utf-8")
        with self.assertRaises(UploadValidationError) as ctx:
            parse_csv_bytes(csv_bytes)
        self.assertIn(str(MAX_RECORDS), str(ctx.exception))


class TestPdfValidation(unittest.TestCase):
    """Test valid, boundary, malformed, encrypted, and scanned PDF inputs."""

    def test_valid_pdf_extracts_non_empty_lines(self):
        pdf_bytes = make_pdf_bytes(["Line one\n\nLine two", "Page two line"])
        records = parse_pdf_bytes(pdf_bytes)
        self.assertEqual(records, ["Line one", "Line two", "Page two line"])

    def test_empty_and_oversized_pdf_rejected(self):
        with self.assertRaises(UploadValidationError):
            parse_pdf_bytes(b"")

        oversized = FakeUploadedFile(b"%PDF-1.4\n", reported_size=MAX_UPLOAD_SIZE_BYTES + 1)
        with self.assertRaises(UploadValidationError) as ctx:
            read_uploaded_file_bytes(oversized, "PDF")
        self.assertIn("10 MB", str(ctx.exception))

        with self.assertRaises(UploadValidationError):
            parse_pdf_bytes(make_pdf_bytes(["hello"]), max_bytes=10)

    def test_invalid_pdf_magic_header_rejected(self):
        with self.assertRaises(UploadValidationError) as ctx:
            parse_pdf_bytes(b"NOT_A_PDF_FILE_CONTENT")
        self.assertIn("valid PDF header", str(ctx.exception))

    def test_malformed_pdf_with_pdf_header_rejected(self):
        with self.assertRaises(UploadValidationError) as ctx:
            parse_pdf_bytes(b"%PDF-1.7\ncorrupted-binary-body-%%%")
        self.assertIn("malformed", str(ctx.exception).lower())

    def test_encrypted_pdf_rejected(self):
        encrypted_bytes = make_pdf_bytes(["Secret line"], encrypted=True)
        with self.assertRaises(UploadValidationError) as ctx:
            parse_pdf_bytes(encrypted_bytes)
        self.assertIn("encrypted", str(ctx.exception).lower())

    def test_over_100_page_pdf_rejected(self):
        pages = [f"Page {i}" for i in range(MAX_PDF_PAGES + 1)]
        pdf_bytes = make_pdf_bytes(pages)
        with self.assertRaises(UploadValidationError) as ctx:
            parse_pdf_bytes(pdf_bytes)
        self.assertIn(str(MAX_PDF_PAGES), str(ctx.exception))

    def test_zero_text_scanned_pdf_rejected_with_clear_message(self):
        pdf_bytes = make_pdf_bytes([""])
        with self.assertRaises(UploadValidationError) as ctx:
            parse_pdf_bytes(pdf_bytes)
        self.assertIn("scanned", str(ctx.exception).lower())

    def test_pdf_over_max_records_rejected_without_truncation(self):
        pages = [
            "\n".join(f"Page {page_idx} line {line_idx}" for line_idx in range(25))
            for page_idx in range(45)
        ]  # 45 pages <= MAX_PDF_PAGES (100), 1,125 lines > MAX_RECORDS (1000)
        pdf_bytes = make_pdf_bytes(pages)
        with self.assertRaises(UploadValidationError) as ctx:
            parse_pdf_bytes(pdf_bytes)
        self.assertIn(str(MAX_RECORDS), str(ctx.exception))

    def test_pdf_with_metadata_valid_single_and_multipage(self):
        pdf_bytes = make_pdf_bytes(["Line A\nLine B", "Line C"])
        records, page_count = parse_pdf_bytes_with_metadata(pdf_bytes)
        self.assertEqual(records, ["Line A", "Line B", "Line C"])
        self.assertEqual(page_count, 2)
        self.assertEqual(records, parse_pdf_bytes(pdf_bytes))

    def test_pdf_with_metadata_rejects_empty_invalid_and_encrypted(self):
        for bad_payload in (b"", b"NOT_A_PDF", b"%PDF-1.7\ncorrupt-body"):
            with self.assertRaises(UploadValidationError):
                parse_pdf_bytes_with_metadata(bad_payload)

        scanned_empty = make_pdf_bytes(["", "   "])
        with self.assertRaises(UploadValidationError) as ctx:
            parse_pdf_bytes_with_metadata(scanned_empty)
        self.assertIn("scanned", str(ctx.exception).lower())

        encrypted_bytes = make_pdf_bytes(["Protected text"], encrypted=True)
        with self.assertRaises(UploadValidationError) as ctx:
            parse_pdf_bytes_with_metadata(encrypted_bytes)
        self.assertIn("encrypted", str(ctx.exception).lower())

    def test_pdf_below_at_and_above_10mb_limit(self):
        # Below 10 MB
        small_pdf = make_pdf_bytes(["Line one\nLine two"])
        recs_small, pages_small = parse_pdf_bytes_with_metadata(small_pdf)
        self.assertEqual(recs_small, ["Line one", "Line two"])
        self.assertEqual(pages_small, 1)

        # Exactly at 10 MB (10 * 1024 * 1024 bytes)
        pad_len = MAX_UPLOAD_SIZE_BYTES - len(small_pdf)
        exact_10mb_pdf = small_pdf + b"\n%" + (b" " * (pad_len - 2))
        self.assertEqual(len(exact_10mb_pdf), MAX_UPLOAD_SIZE_BYTES)
        recs_at, pages_at = parse_pdf_bytes_with_metadata(exact_10mb_pdf)
        self.assertEqual(recs_at, ["Line one", "Line two"])
        self.assertEqual(pages_at, 1)

        # Above 10 MB (10 MB + 1 byte)
        over_10mb_pdf = exact_10mb_pdf + b" "
        self.assertEqual(len(over_10mb_pdf), MAX_UPLOAD_SIZE_BYTES + 1)
        with self.assertRaises(UploadValidationError) as ctx:
            parse_pdf_bytes_with_metadata(over_10mb_pdf)
        self.assertIn("10 MB", str(ctx.exception))

        oversized_file = FakeUploadedFile(b"%PDF-1.4\n", reported_size=MAX_UPLOAD_SIZE_BYTES + 1)
        with self.assertRaises(UploadValidationError) as ctx2:
            read_uploaded_file_bytes(oversized_file, "PDF")
        self.assertIn("10 MB", str(ctx2.exception))

    def test_pdf_with_metadata_enforces_page_limit_boundary(self):
        at_limit_pdf = make_pdf_bytes([f"Page {i}" for i in range(MAX_PDF_PAGES)])
        records, page_count = parse_pdf_bytes_with_metadata(at_limit_pdf)
        self.assertEqual(page_count, MAX_PDF_PAGES)
        self.assertEqual(len(records), MAX_PDF_PAGES)

        over_limit_pdf = make_pdf_bytes([f"Page {i}" for i in range(MAX_PDF_PAGES + 1)])
        with self.assertRaises(UploadValidationError) as ctx:
            parse_pdf_bytes_with_metadata(over_limit_pdf)
        self.assertIn(str(MAX_PDF_PAGES), str(ctx.exception))


class TestAppUploadIntegrationWiring(unittest.TestCase):
    """Verify app.py delegates CSV/PDF parsing to upload_utils safely."""

    def test_app_py_uses_upload_utils_without_raw_read_csv_or_fitz_open(self):
        source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("from upload_utils import", source)
        self.assertIn("parse_csv_bytes", source)
        self.assertIn("parse_pdf_bytes", source)
        self.assertIn("parse_pdf_bytes_with_metadata", source)
        self.assertIn("read_uploaded_file_bytes", source)
        self.assertIn("except UploadValidationError as exc:", source)
        self.assertNotIn("pd.read_csv(", source)
        self.assertNotIn("fitz.open(", source)

    def test_app_py_recovers_from_stale_cached_upload_utils_module(self):
        import model_utils  # noqa: F401 - keep torch/model_utils in sys.modules across AppTest runs
        from streamlit.testing.v1 import AppTest

        stale_mod = types.ModuleType("upload_utils")
        stale_mod.__file__ = str(REPO_ROOT / "upload_utils.py")
        stale_mod.__spec__ = sys.modules["upload_utils"].__spec__

        with patch.dict(sys.modules, {"upload_utils": stale_mod}):
            at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30)
            at.run()
            self.assertEqual(list(at.exception), [])
            reloaded = sys.modules["upload_utils"]
            self.assertTrue(hasattr(reloaded, "parse_pdf_bytes_with_metadata"))
            self.assertTrue(hasattr(reloaded, "parse_pdf_bytes"))

    def test_streamlit_config_and_upload_limits_match_10mb_and_show_limitations(self):
        import tomllib
        from streamlit.testing.v1 import AppTest

        config_path = REPO_ROOT / ".streamlit" / "config.toml"
        config_data = tomllib.loads(config_path.read_text(encoding="utf-8"))
        expected_mb = MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)
        self.assertEqual(config_data.get("server", {}).get("maxUploadSize"), expected_mb)

        app_source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertEqual(app_source.count("max_upload_size=max_mb"), 2)

        # Verify CSV & PDF limitation notes and oversized file friendly error before analysis
        oversized_csv = FakeUploadedFile(b"col\na\n", reported_size=MAX_UPLOAD_SIZE_BYTES + 1)
        oversized_csv.name = "too_large.csv"
        oversized_pdf = FakeUploadedFile(b"%PDF-1.4\n", reported_size=MAX_UPLOAD_SIZE_BYTES + 1)
        oversized_pdf.name = "too_large.pdf"

        with patch("model_utils.SentenceTransformer", side_effect=AssertionError("Model must not load for oversized upload")):
            with patch("streamlit.file_uploader", return_value=oversized_csv):
                at_csv = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30)
                at_csv.run()
                csv_md = "\n".join(m.value for m in at_csv.markdown)
                self.assertIn("How your CSV is analysed", csv_md)
                self.assertIn("compares text in the first column", csv_md)
                self.assertTrue(any("10 MB" in err.value for err in at_csv.error))

            with patch("streamlit.file_uploader", return_value=oversized_pdf):
                at_pdf = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30)
                at_pdf.run()
                at_pdf.radio[0].set_value("PDF Document")
                at_pdf.run()
                pdf_md = "\n".join(m.value for m in at_pdf.markdown)
                self.assertIn("100 pages", pdf_md)
                self.assertIn("1,000 extracted lines", pdf_md)
                self.assertTrue(any("10 MB" in err.value for err in at_pdf.error))


if __name__ == "__main__":
    unittest.main()
