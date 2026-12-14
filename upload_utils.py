"""CSV and PDF upload validation and parsing helpers for DupDetector AI."""

import io
import fitz
import pandas as pd


MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PDF_PAGES = 100
MAX_RECORDS = 1000

_ALLOWED_CONTROL_CHARS = {"\t", "\n", "\r"}


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails format, content, or resource checks."""


def validate_upload_bytes(raw_bytes, file_label, max_bytes=MAX_UPLOAD_SIZE_BYTES):
    """Validate that an uploaded payload is non-empty bytes within max_bytes."""
    if isinstance(raw_bytes, bytearray):
        raw_bytes = bytes(raw_bytes)
    if raw_bytes is None or not isinstance(raw_bytes, bytes):
        raise UploadValidationError(f"Invalid {file_label} upload payload.")
    if len(raw_bytes) == 0:
        raise UploadValidationError(f"The uploaded {file_label} file is empty.")
    if len(raw_bytes) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise UploadValidationError(
            f"The uploaded {file_label} file exceeds the {max_mb} MB limit."
        )


def read_uploaded_file_bytes(uploaded_file, file_label, max_bytes=MAX_UPLOAD_SIZE_BYTES):
    """Safely read bytes from an uploaded file object after pre-checking size."""
    if uploaded_file is None:
        raise UploadValidationError(f"No {file_label} file was provided.")

    file_size = getattr(uploaded_file, "size", None)
    if file_size is not None:
        if file_size == 0:
            raise UploadValidationError(f"The uploaded {file_label} file is empty.")
        if file_size > max_bytes:
            max_mb = max_bytes // (1024 * 1024)
            raise UploadValidationError(
                f"The uploaded {file_label} file exceeds the {max_mb} MB limit."
            )

    if hasattr(uploaded_file, "getvalue") and file_size is not None:
        raw_bytes = uploaded_file.getvalue()
    elif hasattr(uploaded_file, "read"):
        raw_bytes = uploaded_file.read(max_bytes + 1)
    else:
        raw_bytes = uploaded_file.getvalue()

    validate_upload_bytes(raw_bytes, file_label, max_bytes=max_bytes)
    return raw_bytes if isinstance(raw_bytes, bytes) else bytes(raw_bytes)


def _contains_binary_control_chars(text):
    """Return True if text contains ASCII control characters outside tab/CR/LF."""
    return any(
        ord(ch) < 32 and ch not in _ALLOWED_CONTROL_CHARS
        for ch in text
    )


def validate_record_limit(records, source_label="Input", max_records=MAX_RECORDS):
    """Validate that a record sequence does not exceed max_records without truncation."""
    if len(records) > max_records:
        raise UploadValidationError(
            f"{source_label} exceeds the {max_records}-record limit (received {len(records)})."
        )


def parse_manual_records(user_input, max_records=MAX_RECORDS):
    """Extract non-empty lines from manual text input while enforcing max_records."""
    if not user_input:
        return []

    records = []
    for line in user_input.split("\n"):
        cleaned_line = line.strip()
        if not cleaned_line:
            continue
        records.append(cleaned_line)
        if len(records) > max_records:
            raise UploadValidationError(
                f"Manual input exceeds the {max_records}-record limit."
            )
    return records


def parse_csv_bytes(
    raw_bytes,
    max_bytes=MAX_UPLOAD_SIZE_BYTES,
    max_records=MAX_RECORDS,
):
    """Validate and extract first-column text records from CSV bytes."""
    validate_upload_bytes(raw_bytes, "CSV", max_bytes=max_bytes)

    if not isinstance(raw_bytes, bytes):
        raw_bytes = bytes(raw_bytes)

    if b"\x00" in raw_bytes:
        raise UploadValidationError(
            "The uploaded CSV file appears to be binary or corrupted."
        )

    try:
        decoded_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UploadValidationError(
            "The uploaded CSV file must be valid UTF-8 encoded text."
        ) from exc

    if _contains_binary_control_chars(decoded_text):
        raise UploadValidationError(
            "The uploaded CSV file contains unsupported binary control characters."
        )

    if not decoded_text.strip():
        raise UploadValidationError("The uploaded CSV file is empty.")

    try:
        df = pd.read_csv(io.StringIO(decoded_text))
    except pd.errors.EmptyDataError as exc:
        raise UploadValidationError(
            "The uploaded CSV file contains no data or columns."
        ) from exc
    except (pd.errors.ParserError, ValueError) as exc:
        raise UploadValidationError(
            "Unable to parse the CSV file. Please check that it is properly formatted."
        ) from exc

    if df.shape[1] == 0:
        raise UploadValidationError("The uploaded CSV file has no columns.")
    if df.empty:
        raise UploadValidationError("The uploaded CSV file contains no data rows.")

    records = []
    for value in df.iloc[:, 0].dropna():
        text = str(value).strip()
        if not text:
            continue
        records.append(text)
        if len(records) > max_records:
            raise UploadValidationError(
                f"CSV file exceeds the {max_records}-record limit."
            )
    if not records:
        raise UploadValidationError(
            "No usable text records were found in the first column of the CSV file."
        )

    return records


def parse_pdf_bytes_with_metadata(
    raw_bytes,
    max_bytes=MAX_UPLOAD_SIZE_BYTES,
    max_pages=MAX_PDF_PAGES,
    max_records=MAX_RECORDS,
):
    """Validate and extract non-empty text lines plus page count from PDF bytes in memory."""
    validate_upload_bytes(raw_bytes, "PDF", max_bytes=max_bytes)

    if not isinstance(raw_bytes, bytes):
        raw_bytes = bytes(raw_bytes)

    if not raw_bytes.lstrip().startswith(b"%PDF-"):
        raise UploadValidationError(
            "The uploaded file does not have a valid PDF header."
        )

    records = []
    page_count = 0
    try:
        with fitz.open(stream=raw_bytes, filetype="pdf") as pdf:
            if pdf.is_encrypted or pdf.needs_pass:
                raise UploadValidationError(
                    "Encrypted or password-protected PDF files are not supported."
                )

            page_count = pdf.page_count
            if page_count == 0:
                raise UploadValidationError("The uploaded PDF file has no pages.")
            if page_count > max_pages:
                raise UploadValidationError(
                    f"The uploaded PDF has {page_count} pages, exceeding the {max_pages}-page limit."
                )

            for page in pdf:
                for line in page.get_text().split("\n"):
                    stripped_line = line.strip()
                    if not stripped_line:
                        continue
                    records.append(stripped_line)
                    if len(records) > max_records:
                        raise UploadValidationError(
                            f"PDF document exceeds the {max_records}-record limit."
                        )
    except UploadValidationError:
        raise
    except (fitz.FileDataError, RuntimeError, ValueError) as exc:
        raise UploadValidationError(
            "Unable to read the PDF file. It may be malformed or corrupted."
        ) from exc

    if not records:
        raise UploadValidationError(
            "No extractable text was found in the PDF. Scanned or image-only PDFs are not supported."
        )

    return records, page_count


def parse_pdf_bytes(
    raw_bytes,
    max_bytes=MAX_UPLOAD_SIZE_BYTES,
    max_pages=MAX_PDF_PAGES,
    max_records=MAX_RECORDS,
):
    """Validate and extract non-empty text lines from PDF bytes in memory."""
    records, _ = parse_pdf_bytes_with_metadata(
        raw_bytes,
        max_bytes=max_bytes,
        max_pages=max_pages,
        max_records=max_records,
    )
    return records
