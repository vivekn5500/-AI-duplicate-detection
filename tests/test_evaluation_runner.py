"""Focused unit and gated local-model tests for T-12F-E3-B run_evaluation.py."""

import ast
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import run_evaluation
from eval_utils import EvaluationError
from model_utils import ModelLoadError
from pipeline_utils import PipelineExecutionError
from translation_utils import (
    FAILURE_RATE_LIMITED,
    FAILURE_TIMEOUT,
    STATUS_FALLBACK_FAILED,
    STATUS_TRANSLATED,
    TranslationResult,
    TranslationSummary,
)


BENCHMARK_PATH = REPO_ROOT / "eval" / "benchmark_pairs.json"


def _write_temp_dataset(tmp_dir, payload):
    path = Path(tmp_dir) / "dataset.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _mock_encode_for_texts(texts):
    """Deterministic 4D float32 encoder producing distinct unit vectors per text topic."""
    vecs = []
    for text in texts:
        if "alpha" in text or "exact" in text or "format" in text or "hello" in text:
            vecs.append([1.0, 0.0, 0.0, 0.0])
        elif "beta" in text:
            vecs.append([0.0, 1.0, 0.0, 0.0])
        else:
            # Pseudo-deterministic orthogonal-ish vector per distinct string
            h = sum(ord(ch) for ch in text)
            vecs.append([0.3, 0.3, float((h % 7) + 1), float((h % 5) + 1)])
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / norms


class TestRunnerArchitectureAndIsolation(unittest.TestCase):
    """Verify run_evaluation.py does not import Streamlit and keeps Mode A isolated."""

    def test_run_evaluation_does_not_import_streamlit(self):
        source = (REPO_ROOT / "run_evaluation.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported_modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.add(node.module.split(".")[0])
        self.assertNotIn("streamlit", imported_modules)

    def test_mode_a_default_makes_zero_translation_calls_on_full_80_pairs(self):
        with patch(
            "run_evaluation.translate_records",
            side_effect=AssertionError("Mode A must never call translate_records"),
        ), patch(
            "deep_translator.GoogleTranslator.translate",
            side_effect=AssertionError("Mode A must never call GoogleTranslator"),
        ):
            report = run_evaluation.run_benchmark_evaluation(
                dataset_path=BENCHMARK_PATH,
                allow_external_translation=False,
                encode_fn=_mock_encode_for_texts,
            )

        self.assertEqual(report["mode"], run_evaluation.MODE_ORIGINAL)
        self.assertEqual(report["embedding_dim"], 4)
        self.assertEqual(report["total_pairs"], 80)
        self.assertEqual(report["evaluated_count"], 80)
        self.assertTrue(report["evaluation_complete"])
        self.assertEqual(report["translation_coverage"]["non_english_texts_sent"], 0)
        self.assertEqual(len(report["threshold_sweep"]), 8)
        self.assertEqual(len(report["category_metrics_at_0_75"]), 8)
        self.assertEqual(
            set(report["language_pair_metrics_at_0_75"].keys()),
            {"en-en", "hi-hi", "mr-mr", "hi-en", "mr-en", "hi-mr"},
        )
        # Ensure N/A indicator appears in formatted console output for single-polarity categories
        console = run_evaluation.format_console_report(report)
        self.assertIn("[UNTRANSLATED]", console)
        self.assertIn("N/A", console)
        # Ensure raw benchmark text is not duplicated into per-pair JSON
        sample_pair = report["per_pair_results"][0]
        self.assertNotIn("text_a", sample_pair)
        self.assertNotIn("text_b", sample_pair)


class TestModeBOptInAlignmentAndFallbacks(unittest.TestCase):
    """Verify Mode B consent, English skipping, index alignment, and fallback exclusion."""

    def _sample_pairs(self):
        return {
            "schema_version": "1.0",
            "dataset_name": "mode_b_test",
            "pairs": [
                {
                    "pair_id": "en_only",
                    "text_a": "Alpha system online.",
                    "text_b": "Alpha system online.",
                    "label": 1,
                    "category": "exact_duplicate",
                    "language_a": "en",
                    "language_b": "en",
                },
                {
                    "pair_id": "hi_en_ok",
                    "text_a": "यह अल्फा प्रणाली है।",
                    "text_b": "Alpha system online.",
                    "label": 1,
                    "category": "multilingual_equivalent",
                    "language_a": "hi",
                    "language_b": "en",
                },
                {
                    "pair_id": "mr_en_fallback",
                    "text_a": "ही बीटा प्रणाली आहे.",
                    "text_b": "Beta system offline.",
                    "label": 0,
                    "category": "multilingual_non_equivalent",
                    "language_a": "mr",
                    "language_b": "en",
                },
            ],
        }

    def test_mode_b_translates_only_non_english_and_excludes_fallback_pairs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_path = _write_temp_dataset(tmp_dir, self._sample_pairs())
            captured_records = []

            def fake_translate(records):
                captured_records.extend(records)
                return TranslationSummary(
                    total=2,
                    translated_count=1,
                    skipped_count=0,
                    fallback_count=1,
                    failure_reasons={FAILURE_RATE_LIMITED: 1},
                    results=[
                        TranslationResult(
                            index=0,
                            original_text=records[0],
                            translated_text="Alpha system online.",
                            status=STATUS_TRANSLATED,
                            was_skipped=False,
                            used_fallback=False,
                            failure_reason=None,
                        ),
                        TranslationResult(
                            index=1,
                            original_text=records[1],
                            translated_text=records[1],
                            status=STATUS_FALLBACK_FAILED,
                            was_skipped=False,
                            used_fallback=True,
                            failure_reason=FAILURE_RATE_LIMITED,
                        ),
                    ],
                )

            report = run_evaluation.run_benchmark_evaluation(
                dataset_path=dataset_path,
                allow_external_translation=True,
                encode_fn=_mock_encode_for_texts,
                translate_fn=fake_translate,
            )

        # English entries must never be sent to translator
        self.assertEqual(
            captured_records,
            ["यह अल्फा प्रणाली है।", "ही बीटा प्रणाली आहे."],
        )
        self.assertEqual(report["mode"], run_evaluation.MODE_TRANSLATION_ASSISTED)
        self.assertEqual(report["total_pairs"], 3)
        self.assertEqual(report["evaluated_count"], 2)
        self.assertFalse(report["evaluation_complete"])

        cov = report["translation_coverage"]
        self.assertEqual(cov["non_english_texts_sent"], 2)
        self.assertEqual(cov["skipped_known_english_count"], 4)
        self.assertEqual(cov["translated_count"], 1)
        self.assertEqual(cov["fallback_count"], 1)
        self.assertEqual(cov["incomplete_pair_ids"], ["mr_en_fallback"])
        self.assertFalse(cov["translation_complete"])

        by_id = {p["pair_id"]: p for p in report["per_pair_results"]}
        self.assertTrue(by_id["en_only"]["eligible"])
        self.assertTrue(by_id["hi_en_ok"]["eligible"])
        self.assertFalse(by_id["mr_en_fallback"]["eligible"])
        self.assertIsNone(by_id["mr_en_fallback"]["score"])
        self.assertTrue(by_id["mr_en_fallback"]["used_fallback"])

    def test_mode_b_cli_prints_notice_and_requires_explicit_flag(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_path = _write_temp_dataset(
                tmp_dir,
                {
                    "schema_version": "1.0",
                    "dataset_name": "cli_test",
                    "pairs": [self._sample_pairs()["pairs"][0]],
                },
            )
            json_out = Path(tmp_dir) / "report.json"

            fake_model = Mock()
            fake_model.encode.side_effect = _mock_encode_for_texts

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with patch("run_evaluation.load_sentence_transformer", return_value=fake_model), patch(
                "run_evaluation.translate_records",
                side_effect=AssertionError("Must not call translate_records without flag"),
            ), contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                rc = run_evaluation.main(
                    ["--dataset", str(dataset_path), "--json-out", str(json_out)]
                )

            self.assertEqual(rc, 0)
            self.assertTrue(json_out.exists())
            saved = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(saved["mode"], run_evaluation.MODE_ORIGINAL)
            self.assertEqual(saved["model_name"], run_evaluation.DEFAULT_MODEL_NAME)
            self.assertEqual(stderr_buf.getvalue(), "")

            # With --allow-external-translation, stderr must warn before external calls
            stdout_b = io.StringIO()
            stderr_b = io.StringIO()
            with tempfile.TemporaryDirectory() as tmp_b:
                ds_b = _write_temp_dataset(tmp_b, self._sample_pairs())
                with patch("run_evaluation.load_sentence_transformer", return_value=fake_model), patch(
                    "run_evaluation.translate_records",
                    return_value=TranslationSummary(
                        total=2,
                        translated_count=0,
                        skipped_count=0,
                        fallback_count=2,
                        failure_reasons={FAILURE_TIMEOUT: 2},
                        results=[
                            TranslationResult(0, "यह अल्फा प्रणाली है।", "यह अल्फा प्रणाली है।", STATUS_FALLBACK_FAILED, False, True, FAILURE_TIMEOUT),
                            TranslationResult(1, "ही बीटा प्रणाली आहे.", "ही बीटा प्रणाली आहे.", STATUS_FALLBACK_FAILED, False, True, FAILURE_TIMEOUT),
                        ],
                    ),
                ), contextlib.redirect_stdout(stdout_b), contextlib.redirect_stderr(stderr_b):
                    rc_b = run_evaluation.main(
                        ["--dataset", str(ds_b), "--allow-external-translation"]
                    )
            self.assertEqual(rc_b, 2)  # Incomplete coverage returns non-zero code 2
            self.assertIn("Google Translate", stderr_b.getvalue())
            self.assertIn("Incomplete IDs", stdout_b.getvalue())

    def test_translation_index_alignment_mismatch_raises_evaluation_error(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_path = _write_temp_dataset(tmp_dir, self._sample_pairs())

            def misaligned_translate(records):
                return TranslationSummary(
                    total=2,
                    translated_count=2,
                    skipped_count=0,
                    fallback_count=0,
                    failure_reasons={},
                    results=[
                        TranslationResult(1, records[0], "Alpha", STATUS_TRANSLATED, False, False),
                        TranslationResult(0, records[1], "Beta", STATUS_TRANSLATED, False, False),
                    ],
                )

            with self.assertRaises(EvaluationError) as ctx:
                run_evaluation.run_benchmark_evaluation(
                    dataset_path=dataset_path,
                    allow_external_translation=True,
                    encode_fn=_mock_encode_for_texts,
                    translate_fn=misaligned_translate,
                )
            self.assertIn("alignment", str(ctx.exception).lower())


class TestDatasetValidationAndErrorHandling(unittest.TestCase):
    """Verify empty cleaned text, malformed datasets, incomplete scores, and ModelLoadError."""

    def test_empty_cleaned_text_rejected_identifying_pair_id(self):
        bad_dataset = {
            "schema_version": "1.0",
            "pairs": [
                {
                    "pair_id": "punct_bad_01",
                    "text_a": "--- !!! ???",
                    "text_b": "Valid text",
                    "label": 0,
                    "category": "unrelated",
                    "language_a": "en",
                    "language_b": "en",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_path = _write_temp_dataset(tmp_dir, bad_dataset)
            with self.assertRaises(EvaluationError) as ctx:
                run_evaluation.load_benchmark_dataset(dataset_path)
            self.assertIn("punct_bad_01", str(ctx.exception))

    def test_mode_b_empty_translated_cleaned_text_rejected_identifying_pair_id(self):
        dataset = {
            "schema_version": "1.0",
            "pairs": [
                {
                    "pair_id": "tr_empty_01",
                    "text_a": "नमस्ते",
                    "text_b": "Hello",
                    "label": 1,
                    "category": "multilingual_equivalent",
                    "language_a": "hi",
                    "language_b": "en",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_path = _write_temp_dataset(tmp_dir, dataset)

            def empty_translation(records):
                return TranslationSummary(
                    total=1,
                    translated_count=1,
                    skipped_count=0,
                    fallback_count=0,
                    failure_reasons={},
                    results=[
                        TranslationResult(0, records[0], "---", STATUS_TRANSLATED, False, False)
                    ],
                )

            with self.assertRaises(EvaluationError) as ctx:
                run_evaluation.run_benchmark_evaluation(
                    dataset_path=dataset_path,
                    allow_external_translation=True,
                    encode_fn=_mock_encode_for_texts,
                    translate_fn=empty_translation,
                )
            self.assertIn("tr_empty_01", str(ctx.exception))

    def test_invalid_datasets_and_incomplete_embeddings_rejected(self):
        bad_payloads = [
            [],
            {"schema_version": "", "pairs": []},
            {"schema_version": "1.0", "pairs": []},
            {"schema_version": "1.0", "pairs": [{"pair_id": "x"}]},
            {
                "schema_version": "1.0",
                "pairs": [
                    {
                        "pair_id": "bool_lbl",
                        "text_a": "One",
                        "text_b": "Two",
                        "label": True,
                        "category": "unrelated",
                        "language_a": "en",
                        "language_b": "en",
                    }
                ],
            },
        ]
        for bad_payload in bad_payloads:
            with tempfile.TemporaryDirectory() as tmp_dir:
                dataset_path = _write_temp_dataset(tmp_dir, bad_payload)
                with self.assertRaises(EvaluationError):
                    run_evaluation.load_benchmark_dataset(dataset_path)

        # Incomplete embeddings (wrong row count) must fail with PipelineExecutionError
        valid_ds = {
            "schema_version": "1.0",
            "pairs": [
                {
                    "pair_id": "p1",
                    "text_a": "Alpha text",
                    "text_b": "Beta text",
                    "label": 0,
                    "category": "unrelated",
                    "language_a": "en",
                    "language_b": "en",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_path = _write_temp_dataset(tmp_dir, valid_ds)
            with self.assertRaises(PipelineExecutionError):
                run_evaluation.run_benchmark_evaluation(
                    dataset_path=dataset_path,
                    encode_fn=lambda texts: np.array([[1.0, 0.0]], dtype=float),
                )

    def test_cli_handles_model_load_error_cleanly(self):
        stderr_buf = io.StringIO()
        with patch(
            "run_evaluation.load_sentence_transformer",
            side_effect=ModelLoadError("Offline and uncached"),
        ), contextlib.redirect_stderr(stderr_buf):
            rc = run_evaluation.main(["--dataset", str(BENCHMARK_PATH)])
        self.assertEqual(rc, 1)
        self.assertIn("Offline and uncached", stderr_buf.getvalue())

    def test_cli_model_flag_selects_requested_model(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = _write_temp_dataset(
                tmp_dir,
                {
                    "schema_version": "1.0",
                    "dataset_name": "model_flag_test",
                    "pairs": [
                        {
                            "pair_id": "p1",
                            "text_a": "Alpha item",
                            "text_b": "Alpha item",
                            "label": 1,
                            "category": "exact_duplicate",
                            "language_a": "en",
                            "language_b": "en",
                        }
                    ],
                },
            )
            fake_model = Mock()
            fake_model.encode.side_effect = _mock_encode_for_texts
            seen_names = []

            def fake_loader(name):
                seen_names.append(name)
                return fake_model

            stdout_buf = io.StringIO()
            with patch("run_evaluation.load_sentence_transformer", side_effect=fake_loader), contextlib.redirect_stdout(stdout_buf):
                rc = run_evaluation.main(
                    [
                        "--dataset",
                        str(ds),
                        "--model",
                        "paraphrase-multilingual-MiniLM-L12-v2",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(seen_names, ["paraphrase-multilingual-MiniLM-L12-v2"])
            self.assertIn("paraphrase-multilingual-MiniLM-L12-v2", stdout_buf.getvalue())


class TestCachedRealModelModeASmoke(unittest.TestCase):
    """Optional offline smoke check using the locally cached default model if available."""

    def test_mode_a_runs_against_local_cached_model_when_present(self):
        try:
            model = run_evaluation.load_sentence_transformer(
                run_evaluation.DEFAULT_MODEL_NAME,
                model_cls=lambda name, local_files_only=False: __import__(
                    "sentence_transformers"
                ).SentenceTransformer(name, local_files_only=True),
            )
        except ModelLoadError:
            self.skipTest(
                f"{run_evaluation.DEFAULT_MODEL_NAME} is not cached locally for offline smoke test."
            )

        with patch(
            "run_evaluation.translate_records",
            side_effect=AssertionError("Mode A must not call translate_records"),
        ):
            report = run_evaluation.run_benchmark_evaluation(
                dataset_path=BENCHMARK_PATH,
                allow_external_translation=False,
                model_loader=lambda name: model,
            )

        self.assertTrue(report["evaluation_complete"])
        self.assertEqual(report["evaluated_count"], 80)
        self.assertEqual(report["embedding_dim"], 384)
        self.assertEqual(
            report["category_metrics_at_0_75"]["exact_duplicate"]["recall"],
            1.0,
        )
        self.assertEqual(
            report["category_metrics_at_0_75"]["formatting_punctuation"]["recall"],
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
