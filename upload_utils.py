"""CSV and PDF upload validation and parsing helpers for DupDetector AI."""

import csv
import io
import re
import unicodedata
import warnings
from dataclasses import dataclass

import fitz
import pandas as pd


MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PDF_PAGES = 100
MAX_RECORDS = 1000

_ALLOWED_CONTROL_CHARS = {"\t", "\n", "\r"}
_NEGATIVE_NUMBER_RE = re.compile(r"^-(?:\d+(?:\.\d+)?|\.\d+)$")
_HYPHEN_ONLY_RE = re.compile(r"^-{2,}$")
_FORMULA_TRIGGER_CHARS = ("=", "+", "-", "@")
_DIRECT_CONTROL_FORMULA_PREFIXES = ("\t", "\r")


def sanitize_csv_cell(value):
    """Neutralize spreadsheet formula-injection payloads in a CSV cell at export time.

    Spreadsheet applications (Excel, LibreOffice Calc, Google Sheets) can evaluate
    cells starting with '=', '+', '-', '@', tab, or carriage return (including when
    preceded by leading whitespace or ASCII control characters) as formulas.
    Ordinary negative decimal numbers (e.g., '-42', '-123.45'), repeated hyphen
    placeholders ('---'), numeric types, Unicode/Devanagari text, and normal
    identifiers/dates are preserved intact.

    Spreadsheet-safe exports may therefore prefix dangerous formula-like strings
    with a leading single quote ("'"), representing them differently from raw input
    without mutating the original in-memory dataset.
    """
    if not isinstance(value, str) or value == "":
        return value

    if _NEGATIVE_NUMBER_RE.fullmatch(value) or _HYPHEN_ONLY_RE.fullmatch(value):
        return value

    if value[0] in _DIRECT_CONTROL_FORMULA_PREFIXES:
        return "'" + value

    idx = 0
    length = len(value)
    while idx < length:
        ch = value[idx]
        code = ord(ch)
        if ch.isspace() or code < 32 or code == 127:
            idx += 1
        else:
            break

    if idx < length and value[idx] in _FORMULA_TRIGGER_CHARS:
        return "'" + value

    return value


@dataclass(frozen=True)
class CsvRowRecord:
    """Immutable original CSV data row with 0-based/1-based positions and cells."""

    row_index: int
    record_number: int
    cells: tuple[str, ...]
    matching_text: str
    is_matched: bool


@dataclass(frozen=True)
class CsvDataset:
    """Immutable original CSV dataset preserved alongside first-column matching records."""

    headers: tuple[str, ...]
    rows: tuple[CsvRowRecord, ...]
    records: tuple[str, ...]
    record_row_indices: tuple[int, ...]
    delimiter: str = ","
    original_column_count: int | None = None

    @property
    def total_rows(self):
        return len(self.rows)

    @property
    def column_count(self):
        return len(self.headers)

    @property
    def original_headers(self):
        if self.original_column_count is None:
            return self.headers
        return self.headers[: self.original_column_count]

    @property
    def has_extra_columns(self):
        return (
            self.original_column_count is not None
            and len(self.headers) > self.original_column_count
        )

    @property
    def extra_column_count(self):
        if not self.has_extra_columns:
            return 0
        return len(self.headers) - int(self.original_column_count)

    def row_for_row_index(self, row_index):
        """Return the original CsvRowRecord for a 0-based CSV data row index."""
        if (
            isinstance(row_index, bool)
            or not isinstance(row_index, int)
            or not (0 <= row_index < len(self.rows))
        ):
            raise IndexError(
                f"CSV row_index {row_index} out of range (0..{len(self.rows) - 1})."
            )
        return self.rows[row_index]

    def row_for_record_position(self, record_pos):
        """Return the original CsvRowRecord for a 0-based position in `self.records`."""
        if (
            isinstance(record_pos, bool)
            or not isinstance(record_pos, int)
            or not (0 <= record_pos < len(self.record_row_indices))
        ):
            raise IndexError(
                f"Extracted record position {record_pos} out of range "
                f"(0..{len(self.record_row_indices) - 1})."
            )
        return self.rows[self.record_row_indices[record_pos]]

    def map_analyzed_records(self, record_indices):
        """Map each analyzed index (0..N-1) to its original CsvRowRecord via record_indices."""
        mapping = {}
        for analyzed_idx, row_idx in enumerate(record_indices):
            if isinstance(row_idx, bool) or not isinstance(row_idx, int):
                raise TypeError(f"Invalid CSV row index at analyzed position {analyzed_idx}.")
            mapping[analyzed_idx] = self.row_for_row_index(row_idx)
        return mapping

    def to_dataframe(self, row_indices=None):
        """Build a fresh DataFrame preserving exact headers, cells, and row order."""
        if row_indices is None:
            selected_rows = self.rows
        else:
            selected_rows = tuple(
                self.row_for_row_index(int(idx) if not isinstance(idx, bool) else idx)
                for idx in row_indices
            )
        data = [list(row.cells) for row in selected_rows]
        return pd.DataFrame(data, columns=list(self.headers))

    def to_csv_bytes(self, row_indices=None, encoding="utf-8-sig", sanitize_formulas=True):
        """Serialize headers and selected rows cleanly with optional spreadsheet formula neutralization."""
        if row_indices is None:
            selected_rows = self.rows
        else:
            selected_rows = tuple(
                self.row_for_row_index(int(idx) if not isinstance(idx, bool) else idx)
                for idx in row_indices
            )
        buf = io.StringIO(newline="")
        writer = csv.writer(
            buf,
            delimiter=self.delimiter,
            quotechar='"',
            doublequote=True,
            quoting=csv.QUOTE_MINIMAL,
            lineterminator="\n",
        )
        if sanitize_formulas:
            writer.writerow([sanitize_csv_cell(col) for col in self.headers])
            for row in selected_rows:
                writer.writerow([sanitize_csv_cell(cell) for cell in row.cells])
        else:
            writer.writerow(list(self.headers))
            for row in selected_rows:
                writer.writerow(list(row.cells))
        return buf.getvalue().encode(encoding)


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


def _detect_alternate_delimiter(decoded_text):
    """Detect a consistent non-comma delimiter only when header and all rows split uniformly."""
    for candidate in (";", "\t", "|"):
        try:
            parsed = [
                row
                for row in csv.reader(io.StringIO(decoded_text), delimiter=candidate)
                if row
            ]
        except csv.Error:
            continue
        if len(parsed) < 2:
            continue
        header_len = len(parsed[0])
        if header_len > 1 and all(len(row) == header_len for row in parsed[1:]):
            return candidate
    return None


def _extract_complete_csv_table(decoded_text, df, delimiter):
    """Extract exact original headers and row cells, preserving duplicate/empty headers and wide rows."""
    try:
        csv_rows = [
            row
            for row in csv.reader(io.StringIO(decoded_text), delimiter=delimiter)
            if row
        ]
    except csv.Error:
        csv_rows = []

    if csv_rows and len(csv_rows) - 1 == len(df):
        raw_headers = list(csv_rows[0])
        original_header_count = len(raw_headers)
        raw_data_rows = [list(row) for row in csv_rows[1:]]
        max_cols = max([len(raw_headers)] + [len(row) for row in raw_data_rows])
        if len(raw_headers) < max_cols:
            raw_headers.extend([""] * (max_cols - len(raw_headers)))
        normalized_rows = [
            tuple(row + [""] * (max_cols - len(row))) if len(row) < max_cols else tuple(row)
            for row in raw_data_rows
        ]
        return tuple(raw_headers), normalized_rows, original_header_count

    raw_headers = [str(col) for col in df.columns]
    normalized_rows = [
        tuple("" if pd.isna(val) else str(val) for val in row)
        for row in df.itertuples(index=False, name=None)
    ]
    return tuple(raw_headers), normalized_rows, len(raw_headers)


def parse_csv_bytes_with_dataset(
    raw_bytes,
    max_bytes=MAX_UPLOAD_SIZE_BYTES,
    max_records=MAX_RECORDS,
):
    """Validate CSV bytes and return an immutable CsvDataset plus first-column matching records."""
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

    if csv.field_size_limit() < max_bytes:
        csv.field_size_limit(max_bytes)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.ParserWarning)
            df = pd.read_csv(
                io.StringIO(decoded_text),
                dtype=str,
                keep_default_na=False,
                index_col=False,
            )
    except pd.errors.EmptyDataError as exc:
        raise UploadValidationError(
            "The uploaded CSV file contains no data or columns."
        ) from exc
    except (pd.errors.ParserError, ValueError) as exc:
        msg = str(exc)
        if "Expected " in msg and " saw " in msg:
            try:
                ragged_rows = [row for row in csv.reader(io.StringIO(decoded_text)) if row]
                max_cols = max((len(r) for r in ragged_rows), default=0)
                if len(ragged_rows) >= 2 and max_cols > len(ragged_rows[0]):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", pd.errors.ParserWarning)
                        wide_df = pd.read_csv(
                            io.StringIO(decoded_text),
                            dtype=str,
                            keep_default_na=False,
                            names=list(range(max_cols)),
                            header=None,
                        )
                    df = wide_df.iloc[1:].reset_index(drop=True)
                else:
                    raise UploadValidationError(
                        "Unable to parse the CSV file. Please check that it is properly formatted."
                    ) from exc
            except (csv.Error, pd.errors.ParserError, ValueError) as inner_exc:
                raise UploadValidationError(
                    "Unable to parse the CSV file. Please check that it is properly formatted."
                ) from inner_exc
        else:
            raise UploadValidationError(
                "Unable to parse the CSV file. Please check that it is properly formatted."
            ) from exc

    if df.shape[1] == 0:
        raise UploadValidationError("The uploaded CSV file has no columns.")
    if df.empty:
        raise UploadValidationError("The uploaded CSV file contains no data rows.")

    delimiter = ","
    if df.shape[1] == 1:
        detected = _detect_alternate_delimiter(decoded_text)
        if detected is not None:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", pd.errors.ParserWarning)
                    alt_df = pd.read_csv(
                        io.StringIO(decoded_text),
                        sep=detected,
                        dtype=str,
                        keep_default_na=False,
                        index_col=False,
                    )
                if alt_df.shape[1] > 1 and not alt_df.empty:
                    df = alt_df
                    delimiter = detected
            except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError):
                pass

    headers, normalized_rows, original_header_count = _extract_complete_csv_table(
        decoded_text, df, delimiter
    )

    rows = []
    records = []
    record_row_indices = []
    for row_idx, cells in enumerate(normalized_rows):
        first_cell = cells[0] if cells else ""
        matching_text = first_cell.strip()
        is_matched = bool(matching_text)
        rows.append(
            CsvRowRecord(
                row_index=row_idx,
                record_number=row_idx + 1,
                cells=cells,
                matching_text=matching_text,
                is_matched=is_matched,
            )
        )
        if is_matched:
            records.append(matching_text)
            record_row_indices.append(row_idx)
            if len(records) > max_records:
                raise UploadValidationError(
                    f"CSV file exceeds the {max_records}-record limit."
                )

    if not records:
        raise UploadValidationError(
            "No usable text records were found in the first column of the CSV file."
        )

    return CsvDataset(
        headers=headers,
        rows=tuple(rows),
        records=tuple(records),
        record_row_indices=tuple(record_row_indices),
        delimiter=delimiter,
        original_column_count=original_header_count,
    )


def parse_csv_bytes(
    raw_bytes,
    max_bytes=MAX_UPLOAD_SIZE_BYTES,
    max_records=MAX_RECORDS,
):
    """Validate and extract first-column text records from CSV bytes."""
    dataset = parse_csv_bytes_with_dataset(
        raw_bytes,
        max_bytes=max_bytes,
        max_records=max_records,
    )
    return list(dataset.records)


def _extract_pdf_page_lines(page):
    """Extract normalized text lines from a searchable PDF page without splitting same-baseline spans."""
    text_flags = fitz.TEXTFLAGS_TEXT & ~fitz.TEXT_PRESERVE_LIGATURES
    page_dict = page.get_text("dict", flags=text_flags)
    extracted = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        merged_lines = []
        for line in block.get("lines", []):
            bbox = line.get("bbox") or (0.0, 0.0, 0.0, 0.0)
            raw_text = "".join(span.get("text", "") for span in line.get("spans", []))
            if not raw_text.strip():
                continue
            if merged_lines:
                prev_bbox, prev_text = merged_lines[-1]
                prev_h = max(1.0, prev_bbox[3] - prev_bbox[1])
                curr_h = max(1.0, bbox[3] - bbox[1])
                min_h = min(prev_h, curr_h)
                max_h = max(prev_h, curr_h)
                y_overlap = min(prev_bbox[3], bbox[3]) - max(prev_bbox[1], bbox[1])
                same_visual_line = (y_overlap / min_h) >= 0.65
                x_gap = bbox[0] - prev_bbox[2]
                # Allow small negative horizontal overlap (common in Devanagari matras/reph) up to normal space width
                adjacent_horizontal = (
                    -0.75 * min_h <= x_gap <= 1.2 * max_h
                    and bbox[0] >= prev_bbox[0] - 2.0
                )
                if same_visual_line and adjacent_horizontal:
                    sep = (
                        ""
                        if (x_gap <= 1.0 or prev_text[-1:].isspace() or raw_text[:1].isspace())
                        else " "
                    )
                    merged_lines[-1] = (
                        (
                            min(prev_bbox[0], bbox[0]),
                            min(prev_bbox[1], bbox[1]),
                            max(prev_bbox[2], bbox[2]),
                            max(prev_bbox[3], bbox[3]),
                        ),
                        prev_text + sep + raw_text,
                    )
                    continue
            merged_lines.append((bbox, raw_text))

        for _, raw_line in merged_lines:
            normalized = unicodedata.normalize("NFC", raw_line.replace("\xa0", " "))
            cleaned = re.sub(r"[ \t]+", " ", normalized).strip()
            if cleaned:
                extracted.append(cleaned)
    return extracted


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
                for stripped_line in _extract_pdf_page_lines(page):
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
