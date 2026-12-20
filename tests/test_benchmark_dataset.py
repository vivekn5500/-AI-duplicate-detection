"""Validation tests for T-12F-E2 labelled semantic evaluation benchmark dataset."""

import json
import sys
import unittest
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from text_utils import clean_text


DATASET_PATH = REPO_ROOT / "eval" / "benchmark_pairs.json"

REQUIRED_PAIR_FIELDS = (
    "pair_id",
    "text_a",
    "text_b",
    "label",
    "category",
    "language_a",
    "language_b",
    "critical_difference_type",
    "notes",
)

EXPECTED_CATEGORY_LABELS = {
    "exact_duplicate": 1,
    "formatting_punctuation": 1,
    "semantic_paraphrase": 1,
    "multilingual_equivalent": 1,
    "hard_negative_lexical": 0,
    "hard_negative_entity_numeric": 0,
    "unrelated": 0,
    "multilingual_non_equivalent": 0,
}

ALLOWED_LANGUAGES = {"en", "hi", "mr"}


def _contains_devanagari(text):
    """Return True if text contains at least one Devanagari character (U+0900..U+097F)."""
    return any("\u0900" <= ch <= "\u097f" for ch in text)


class TestBenchmarkDatasetSchemaAndQuality(unittest.TestCase):
    """Validate structure, balance, language integrity, and uniqueness of benchmark_pairs.json."""

    @classmethod
    def setUpClass(cls):
        cls.raw_text = DATASET_PATH.read_text(encoding="utf-8")
        cls.payload = json.loads(cls.raw_text)
        cls.pairs = cls.payload.get("pairs", [])

    def test_top_level_schema_and_exact_pair_count(self):
        self.assertIsInstance(self.payload, dict)
        self.assertIsInstance(self.payload.get("schema_version"), str)
        self.assertTrue(self.payload["schema_version"].strip())
        self.assertIsInstance(self.pairs, list)
        self.assertEqual(len(self.pairs), 80)

    def test_required_fields_types_and_non_empty_texts(self):
        for pair in self.pairs:
            with self.subTest(pair_id=pair.get("pair_id")):
                for field in REQUIRED_PAIR_FIELDS:
                    self.assertIn(field, pair)

                self.assertIsInstance(pair["pair_id"], str)
                self.assertTrue(pair["pair_id"].strip())

                for text_field in ("text_a", "text_b", "notes"):
                    self.assertIsInstance(pair[text_field], str)
                    self.assertTrue(pair[text_field].strip())

                # Both texts must survive clean_text() as non-empty strings
                self.assertTrue(clean_text(pair["text_a"]))
                self.assertTrue(clean_text(pair["text_b"]))

                # Strict integer 0 or 1, never boolean
                self.assertNotIsInstance(pair["label"], bool)
                self.assertIsInstance(pair["label"], int)
                self.assertIn(pair["label"], (0, 1))

                for lang_field in ("language_a", "language_b"):
                    self.assertIsInstance(pair[lang_field], str)
                    self.assertIn(pair[lang_field], ALLOWED_LANGUAGES)

                diff_type = pair["critical_difference_type"]
                if diff_type is not None:
                    self.assertIsInstance(diff_type, str)
                    self.assertTrue(diff_type.strip())

    def test_category_and_label_distributions(self):
        category_counts = Counter(pair["category"] for pair in self.pairs)
        self.assertEqual(set(category_counts.keys()), set(EXPECTED_CATEGORY_LABELS.keys()))
        for cat, count in category_counts.items():
            self.assertEqual(count, 10, f"Expected 10 pairs in category {cat}, got {count}")

        label_counts = Counter(pair["label"] for pair in self.pairs)
        self.assertEqual(label_counts[1], 40)
        self.assertEqual(label_counts[0], 40)

        for pair in self.pairs:
            expected_label = EXPECTED_CATEGORY_LABELS[pair["category"]]
            self.assertEqual(
                pair["label"],
                expected_label,
                f"Pair {pair['pair_id']} has label {pair['label']} for category {pair['category']}",
            )
            if expected_label == 1:
                self.assertIsNone(pair["critical_difference_type"])
            else:
                self.assertIsNotNone(pair["critical_difference_type"])

    def test_unique_pair_ids_and_no_duplicated_pair_entries(self):
        pair_ids = [pair["pair_id"] for pair in self.pairs]
        self.assertEqual(len(pair_ids), len(set(pair_ids)))

        normalized_pairs = set()
        for pair in self.pairs:
            key = (pair["text_a"].strip(), pair["text_b"].strip())
            reversed_key = (pair["text_b"].strip(), pair["text_a"].strip())
            self.assertNotIn(key, normalized_pairs, f"Duplicate pair found: {pair['pair_id']}")
            self.assertNotIn(reversed_key, normalized_pairs, f"Reversed duplicate pair: {pair['pair_id']}")
            normalized_pairs.add(key)

    def test_hindi_and_marathi_entries_contain_devanagari_and_cross_lingual_mix(self):
        hi_count = 0
        mr_count = 0
        ml_eq_lang_pairs = set()
        ml_neq_lang_pairs = set()

        for pair in self.pairs:
            for lang_key, text_key in (("language_a", "text_a"), ("language_b", "text_b")):
                lang = pair[lang_key]
                text = pair[text_key]
                if lang == "hi":
                    hi_count += 1
                    self.assertTrue(_contains_devanagari(text), f"{pair['pair_id']} {text_key} missing Devanagari")
                elif lang == "mr":
                    mr_count += 1
                    self.assertTrue(_contains_devanagari(text), f"{pair['pair_id']} {text_key} missing Devanagari")

            if pair["category"] == "multilingual_equivalent":
                ml_eq_lang_pairs.add(tuple(sorted((pair["language_a"], pair["language_b"]))))
            elif pair["category"] == "multilingual_non_equivalent":
                ml_neq_lang_pairs.add(tuple(sorted((pair["language_a"], pair["language_b"]))))

        self.assertGreaterEqual(hi_count, 10)
        self.assertGreaterEqual(mr_count, 10)
        # Ensure hi-en, mr-en, and hi-mr are all covered in multilingual categories
        self.assertEqual(ml_eq_lang_pairs, {("en", "hi"), ("en", "mr"), ("hi", "mr")})
        self.assertEqual(ml_neq_lang_pairs, {("en", "hi"), ("en", "mr"), ("hi", "mr")})


if __name__ == "__main__":
    unittest.main()
