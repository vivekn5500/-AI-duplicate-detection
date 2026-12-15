"""Focused regression tests for T-23 DEF-04: Devanagari and Unicode PDF extraction."""

import os
import sys
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import fitz

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from upload_utils import (
    UploadValidationError,
    _extract_pdf_page_lines,
    parse_pdf_bytes,
    parse_pdf_bytes_with_metadata,
)


def _find_devanagari_ttf():
    for fname in ("Nirmala.ttc", "mangal.ttf", "aparaj.ttf"):
        candidate = Path(r"C:\Windows\Fonts") / fname
        if candidate.exists():
            return str(candidate)
    return None


class TestDef04DevanagariPdfExtraction(unittest.TestCase):
    def test_same_baseline_devanagari_spans_with_vertical_shift_are_merged(self):
        """Mimic PyMuPDF line-split caused by matra/reph bounding-box baseline shifts."""
        mock_page = MagicMock()
        mock_page.get_text.return_value = {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {
                            "bbox": (51.0, 140.8, 71.3, 159.5),
                            "spans": [{"text": "मास"}],
                        },
                        {
                            "bbox": (60.6, 137.6, 94.9, 159.5),
                            "spans": [{"text": "िक\xa0का"}],
                        },
                        {
                            "bbox": (94.9, 137.6, 204.1, 159.5),
                            "spans": [{"text": "र्यालय\xa0भुगतान"}],
                        },
                    ],
                }
            ]
        }
        lines = _extract_pdf_page_lines(mock_page)
        self.assertEqual(lines, ["मासिक कार्यालय भुगतान"])

    def test_separate_visual_lines_remain_distinct_records(self):
        mock_page = MagicMock()
        mock_page.get_text.return_value = {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {"bbox": (50.0, 50.0, 200.0, 66.0), "spans": [{"text": "प्रथम ओळ"}]},
                        {"bbox": (50.0, 78.0, 200.0, 94.0), "spans": [{"text": "दुसरी ओळ"}]},
                    ],
                }
            ]
        }
        lines = _extract_pdf_page_lines(mock_page)
        self.assertEqual(lines, ["प्रथम ओळ", "दुसरी ओळ"])

    def test_embedded_ttf_hindi_and_marathi_insert_text_and_textwriter_integrity(self):
        font_path = _find_devanagari_ttf()
        if font_path is None:
            self.skipTest("No Devanagari system TTF font found on this machine.")

        hindi_line = "मासिक कार्यालय बिजली बिल भुगतान पूरा हुआ"
        marathi_line = "मासिक कार्यालय वीज बिल भरणा पूर्ण झाला"
        en_line = "Monthly office electricity bill payment completed"

        # 1) insert_font + insert_text
        doc1 = fitz.open()
        p1 = doc1.new_page()
        p1.insert_font(fontname="dev", fontfile=font_path)
        p1.insert_text((50, 72), hindi_line, fontname="dev", fontsize=12)
        p1.insert_text((50, 100), marathi_line, fontname="dev", fontsize=12)
        p1.insert_text((50, 128), en_line, fontname="helv", fontsize=12)
        recs1, pages1 = parse_pdf_bytes_with_metadata(doc1.tobytes())
        doc1.close()

        self.assertEqual(pages1, 1)
        self.assertEqual(recs1, [hindi_line, marathi_line, en_line])
        for rec in recs1:
            self.assertNotIn("\xa0", rec)
            self.assertEqual(rec, unicodedata.normalize("NFC", rec))

        # 2) TextWriter with embedded Font
        doc2 = fitz.open()
        p2 = doc2.new_page()
        tw = fitz.TextWriter(p2.rect)
        font = fitz.Font(fontfile=font_path)
        tw.append((50, 72), marathi_line, font=font, fontsize=12)
        tw.append((50, 100), hindi_line, font=font, fontsize=12)
        tw.write_text(p2)
        recs2 = parse_pdf_bytes(doc2.tobytes())
        doc2.close()
        self.assertEqual(recs2, [marathi_line, hindi_line])

    def test_nfc_normalization_ligature_expansion_and_scanned_pdf_still_rejected(self):
        # 1) NFD decomposed Devanagari/Latin spans normalize to NFC and strip NBSP
        nfd_text = unicodedata.normalize("NFD", "Café\xa0office\xa0résumé")
        mock_page = MagicMock()
        mock_page.get_text.return_value = {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {"bbox": (50.0, 50.0, 220.0, 66.0), "spans": [{"text": nfd_text}]},
                    ],
                }
            ]
        }
        self.assertEqual(_extract_pdf_page_lines(mock_page), [unicodedata.normalize("NFC", "Café office résumé")])

        # 2) Ligature expansion ('ﬃ' -> 'ffi') on real HTML-box PDF
        doc = fitz.open()
        doc.new_page().insert_htmlbox(fitz.Rect(50, 50, 500, 200), "<p>Monthly office efficiency</p>")
        recs = parse_pdf_bytes(doc.tobytes())
        doc.close()
        self.assertEqual(recs, ["Monthly office efficiency"])

        # 3) Scanned/image-only PDF remains unsupported (no OCR)
        doc_img = fitz.open()
        pg = doc_img.new_page()
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 120, 60), False)
        pix.set_rect(pix.irect, (200, 200, 200))
        pg.insert_image(fitz.Rect(50, 50, 170, 110), pixmap=pix)
        with self.assertRaises(UploadValidationError):
            parse_pdf_bytes(doc_img.tobytes())
        doc_img.close()


if __name__ == "__main__":
    unittest.main()
