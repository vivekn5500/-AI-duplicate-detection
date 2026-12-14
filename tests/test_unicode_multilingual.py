"""Focused unit and integration tests for T-12E Unicode and multilingual integrity."""

import ast
import os
import re
import sys
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import fitz
import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline_utils import run_analysis_pipeline
from text_utils import clean_text
from translation_utils import (
    STATUS_SKIPPED_DISABLED,
    STATUS_TRANSLATED,
    translate_records,
)
from upload_utils import parse_csv_bytes, parse_pdf_bytes


APP_PATH = REPO_ROOT / "app.py"


def load_function_from_app(func_name, extra_globals=None):
    """Compile and return a top-level function defined in app.py."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == func_name
    )
    module_ast = ast.Module(body=[func_node], type_ignores=[])
    ast.fix_missing_locations(module_ast)
    namespace = {"re": re, "unicodedata": unicodedata, "translate_records": translate_records}
    if extra_globals:
        namespace.update(extra_globals)
    exec(compile(module_ast, str(APP_PATH), "exec"), namespace)
    return namespace[func_name]


class TestUnicodeCleanText(unittest.TestCase):
    """Verify clean_text() preserves Indic, accented Latin, and combining marks."""

    @classmethod
    def setUpClass(cls):
        cls.clean_text = staticmethod(clean_text)

    def test_indic_scripts_and_combining_marks_preserved_intact(self):
        cases = [
            ("Hindi", "आज मौसम बहुत सुहावना है।", "आज मौसम बहुत सुहावना है"),
            ("Marathi", "आज हवामान खूप छान आहे!", "आज हवामान खूप छान आहे"),
            ("Bengali", "আজ আবহাওয়া খুব সুন্দর।", "আজ আবহাওয়া খুব সুন্দর"),
            ("Tamil", "இன்று வானிலை மிகவும் நன்றாக உள்ளது.", "இன்று வானிலை மிகவும் நன்றாக உள்ளது"),
            ("Telugu", "ఈ రోజు వాతావరణం చాలా బాగుంది!", "ఈ రోజు వాతావరణం చాలా బాగుంది"),
            ("Gujarati", "આજે હવામાન ખૂબ સારું છે.", "આજે હવામાન ખૂબ સારું છે"),
            ("Devanagari digits", "खाते क्रमांक १२३४.", "खाते क्रमांक १२३४"),
        ]
        for label, raw, expected in cases:
            with self.subTest(script=label):
                self.assertEqual(self.clean_text(raw), expected)

    def test_accented_spanish_french_and_mixed_language_preserved(self):
        self.assertEqual(
            self.clean_text("El clima está muy soleado hoy."),
            "el clima está muy soleado hoy",
        )
        self.assertEqual(
            self.clean_text("Café, naïve, résumé — très bien!"),
            "café naïve résumé très bien",
        )
        self.assertEqual(
            self.clean_text("Order #12 está retrasado — café 2026!"),
            "order 12 está retrasado café 2026",
        )

    def test_nfd_combining_marks_normalized_to_nfc_without_splitting(self):
        nfd_text = "e\u0301clair cafe\u0301"
        cleaned = self.clean_text(nfd_text)
        self.assertEqual(cleaned, "éclair café")
        self.assertTrue(unicodedata.is_normalized("NFC", cleaned))

    def test_nfc_normalization_applied_after_lowercasing(self):
        # Turkish U+0130 ('İ') lowercases to 'i\u0307'; final output stays NFC-normalized
        cleaned = self.clean_text("\u0130stanbul e\u0301clair")
        self.assertTrue(unicodedata.is_normalized("NFC", cleaned))
        self.assertIn("éclair", cleaned)

    def test_devanagari_zwj_and_zwnj_preserved_without_splitting_words(self):
        marathi_zwj = "दर्\u200dया"
        marathi_zwj_nukta = "दर्\u200dय़ा"
        devanagari_zwnj = "क्\u200cष"

        cleaned_zwj = self.clean_text(marathi_zwj)
        cleaned_zwj_nukta = self.clean_text(marathi_zwj_nukta)
        cleaned_zwnj = self.clean_text(devanagari_zwnj)

        self.assertEqual(cleaned_zwj, marathi_zwj)
        self.assertNotIn(" ", cleaned_zwj)
        self.assertEqual(cleaned_zwj_nukta, unicodedata.normalize("NFC", marathi_zwj_nukta))
        self.assertNotIn(" ", cleaned_zwj_nukta)
        self.assertEqual(cleaned_zwnj, devanagari_zwnj)
        self.assertNotIn(" ", cleaned_zwnj)

        # Other Cf format characters (e.g. U+200B ZWSP) are not blindly preserved
        self.assertEqual(self.clean_text("hello\u200bworld"), "hello world")

    def test_joiner_only_and_punctuation_only_clean_to_empty(self):
        for empty_like in ("", "\u200c", "\u200d", "\u200c\u200d", "  \u200c  \u200d  "):
            self.assertEqual(self.clean_text(empty_like), "")

    def test_punctuation_only_returns_empty_and_short_records_preserved(self):
        for punct in ("", "   \t\n ", "--- !!! ??? — _ @ #"):
            self.assertEqual(self.clean_text(punct), "")
        self.assertEqual(self.clean_text("OK"), "ok")
        self.assertEqual(self.clean_text("No"), "no")
        self.assertEqual(self.clean_text("42"), "42")
        self.assertEqual(self.clean_text("好"), "好")
        self.assertEqual(self.clean_text("है"), "है")


class TestSafeTranslateDefault(unittest.TestCase):
    """Verify safe_translate() wrapper defaults to consent_enabled=False."""

    @classmethod
    def setUpClass(cls):
        cls.safe_translate = staticmethod(load_function_from_app("safe_translate"))

    def test_safe_translate_defaults_to_no_external_calls(self):
        with patch("translation_utils.GoogleTranslator") as mocked_gt:
            output = self.safe_translate("El clima está muy soleado hoy.")
        mocked_gt.assert_not_called()
        self.assertEqual(output, "El clima está muy soleado hoy.")


class TestMultilingualPipelineAndUploads(unittest.TestCase):
    """Verify Unicode and short records survive uploads and run_analysis_pipeline()."""

    @classmethod
    def setUpClass(cls):
        cls.clean_text = staticmethod(clean_text)

    def test_short_records_and_unicode_preserved_with_translation_disabled(self):
        records = [
            "OK",
            "No",
            "42",
            "好",
            "है",
            "आज हवामान खूप छान आहे!",
            "--- !!! ???",  # punctuation-only -> discarded
        ]
        translator_factory = Mock()

        def batch_translate(recs):
            return translate_records(
                recs,
                consent_enabled=False,
                translator_factory=translator_factory,
            )

        result = run_analysis_pipeline(
            records=records,
            translate_fn=None,
            clean_fn=self.clean_text,
            encode_fn=lambda texts: np.array([[1.0, 0.0]] * len(texts)),
            similarity_fn=lambda embs: np.ones((len(embs), len(embs))),
            keyword_fn=lambda t: [t.split()[0]],
            batch_translate_fn=batch_translate,
        )

        translator_factory.assert_not_called()
        self.assertEqual(
            result["original_data"],
            ["OK", "No", "42", "好", "है", "आज हवामान खूप छान आहे!"],
        )
        self.assertEqual(
            result["cleaned_data"],
            ["ok", "no", "42", "好", "है", "आज हवामान खूप छान आहे"],
        )
        summary = result["translation_summary"]
        self.assertEqual(summary.skipped_count, 7)
        self.assertTrue(all(r.status == STATUS_SKIPPED_DISABLED for r in summary.results))

    def test_translation_enabled_mocked_preserves_alignment(self):
        records = [
            "The weather is very sunny and warm today.",
            "आज हवामान खूप छान आहे",
            "Order #12 está retrasado",
        ]
        translations = {
            "आज हवामान खूप छान आहे": "The weather is very nice today",
            "Order #12 está retrasado": "Order #12 is delayed",
        }
        fake_translator = Mock()
        fake_translator.translate.side_effect = lambda t: translations[t]

        result = run_analysis_pipeline(
            records=records,
            translate_fn=None,
            clean_fn=self.clean_text,
            encode_fn=lambda texts: np.array([[1.0, 0.0]] * len(texts)),
            similarity_fn=lambda embs: np.ones((len(embs), len(embs))),
            keyword_fn=lambda t: [t.split()[0]],
            batch_translate_fn=lambda recs: translate_records(
                recs,
                consent_enabled=True,
                translator_factory=lambda: fake_translator,
            ),
        )

        self.assertEqual(result["original_data"], records)
        self.assertEqual(
            result["cleaned_data"],
            [
                "the weather is very sunny and warm today",
                "the weather is very nice today",
                "order 12 is delayed",
            ],
        )
        self.assertEqual(result["translation_summary"].translated_count, 2)
        self.assertEqual(result["translation_summary"].results[1].status, STATUS_TRANSLATED)

    def test_utf8_csv_and_pdf_unicode_survive_cleaning(self):
        csv_bytes = "\ufefftext\nEl clima está muy soleado hoy.\nOrder #12 — café\n".encode("utf-8")
        csv_records = parse_csv_bytes(csv_bytes)
        self.assertEqual(
            [self.clean_text(r) for r in csv_records],
            ["el clima está muy soleado hoy", "order 12 café"],
        )

        # Synthetic PDF with Latin-1/accented Unicode supported by built-in Helvetica
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "El clima está muy soleado hoy.\nCafé résumé.")
        pdf_records = parse_pdf_bytes(doc.tobytes())
        self.assertEqual(
            [self.clean_text(r) for r in pdf_records],
            ["el clima está muy soleado hoy", "café résumé"],
        )


class TestStreamlitUnicodeTransparencyNotice(unittest.TestCase):
    """AppTest checks for non-ASCII transparency notice when consent is disabled."""

    def setUp(self):
        self._orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        st.cache_resource.clear()

    def tearDown(self):
        st.cache_resource.clear()
        os.chdir(self._orig_cwd)

    def test_non_ascii_with_consent_disabled_shows_transparency_notice(self):
        fake_model = Mock()
        fake_model.encode.return_value = np.array([[1.0, 0.0], [0.9, 0.1]])

        with patch("model_utils.SentenceTransformer", return_value=fake_model), patch(
            "deep_translator.GoogleTranslator.translate",
            side_effect=AssertionError("Must not call external translator when consent=False"),
        ):
            at = AppTest.from_file(str(APP_PATH), default_timeout=30)
            at.run()
            at.radio[0].set_value("Manual Text")
            at.run()
            at.text_area[0].set_value(
                "आज हवामान खूप छान आहे!\nआज मौसम बहुत सुहावना है।"
            )
            next(b for b in at.button if b.label == "Find Duplicates").click()
            at.run()

            self.assertEqual(list(at.exception), [])
            self.assertEqual(
                at.session_state["cleaned_data"],
                ["आज हवामान खूप छान आहे", "आज मौसम बहुत सुहावना है"],
            )
            info_msgs = [i.value for i in at.info]
            self.assertTrue(
                any("without external translation" in msg for msg in info_msgs),
                f"Expected transparency notice in {info_msgs}",
            )
            self.assertTrue(
                any("multilingual semantic matching" in msg for msg in info_msgs),
            )


if __name__ == "__main__":
    unittest.main()
