"""Standalone CLI and pure-Python evaluation runner for DupDetector AI.

Evaluates the actual SentenceTransformer model (`paraphrase-multilingual-MiniLM-L12-v2`) against
`eval/benchmark_pairs.json` using `text_utils.clean_text`, `pipeline_utils`
embedding/similarity validation, and `eval_utils` threshold-sweep metrics.

Modes:
  - Mode A (`original_text`, default): evaluates original texts after
    `clean_text()` with zero external translation calls.
  - Mode B (`translation_assisted`, requires `--allow-external-translation`):
    translates only entries whose dataset language is not `en` via
    `translation_utils.translate_records()`, excludes fallback/incomplete pairs
    from Mode B metrics, and reports coverage explicitly.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from eval_utils import (
    DEFAULT_EVALUATION_THRESHOLDS,
    EvaluationError,
    evaluate_by_category,
    evaluate_threshold_sweep,
)
from hybrid_matching import analyze_pair, normalize_domain_terminology
from model_utils import DEFAULT_MODEL_NAME, ModelLoadError, load_sentence_transformer
from pipeline_utils import (
    PipelineExecutionError,
    SCORE_OVERSHOOT_TOLERANCE,
    _compute_validated_similarity,
    _generate_validated_embeddings,
    _normalize_identical_cleaned_similarity,
)
from text_utils import clean_text
from translation_utils import (
    STATUS_SKIPPED_ENGLISH,
    STATUS_TRANSLATED,
    translate_records,
)


DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "eval" / "benchmark_pairs.json"
APP_DEFAULT_THRESHOLD = 0.75

MODE_ORIGINAL = "original_text"
MODE_TRANSLATION_ASSISTED = "translation_assisted"

_REQUIRED_PAIR_FIELDS = (
    "pair_id",
    "text_a",
    "text_b",
    "label",
    "category",
    "language_a",
    "language_b",
)


def load_benchmark_dataset(dataset_path=DEFAULT_DATASET_PATH):
    """Load and validate benchmark JSON without mutating source entries."""
    path = Path(dataset_path)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EvaluationError(f"Unable to read benchmark dataset at '{path}': {exc}") from exc

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"Invalid JSON in benchmark dataset '{path}': {exc}") from exc

    if not isinstance(payload, dict):
        raise EvaluationError("Benchmark dataset root must be a JSON object.")

    schema_version = payload.get("schema_version")
    if not isinstance(schema_version, str) or not schema_version.strip():
        raise EvaluationError("Benchmark dataset must include a non-empty 'schema_version'.")

    dataset_name = payload.get("dataset_name", path.stem)
    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise EvaluationError("Benchmark dataset 'dataset_name' must be a non-empty string.")

    pairs = payload.get("pairs")
    if not isinstance(pairs, list) or len(pairs) == 0:
        raise EvaluationError("Benchmark dataset must contain a non-empty 'pairs' list.")

    seen_ids = set()
    validated_pairs = []
    for idx, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            raise EvaluationError(f"Benchmark entry at index {idx} must be a JSON object.")
        for field_name in _REQUIRED_PAIR_FIELDS:
            if field_name not in pair:
                raise EvaluationError(
                    f"Benchmark entry at index {idx} is missing required field '{field_name}'."
                )

        pair_id = pair["pair_id"]
        if not isinstance(pair_id, str) or not pair_id.strip():
            raise EvaluationError(f"Benchmark entry at index {idx} has an invalid 'pair_id'.")
        if pair_id in seen_ids:
            raise EvaluationError(f"Duplicate benchmark pair_id '{pair_id}'.")
        seen_ids.add(pair_id)

        label = pair["label"]
        if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
            raise EvaluationError(
                f"Benchmark pair '{pair_id}' must have integer label 0 or 1, got {label!r}."
            )

        for field_name in ("text_a", "text_b", "category", "language_a", "language_b"):
            val = pair[field_name]
            if not isinstance(val, str) or not val.strip():
                raise EvaluationError(
                    f"Benchmark pair '{pair_id}' field '{field_name}' must be a non-empty string."
                )

        if not clean_text(pair["text_a"]):
            raise EvaluationError(
                f"Pair '{pair_id}' produced empty cleaned text for text_a."
            )
        if not clean_text(pair["text_b"]):
            raise EvaluationError(
                f"Pair '{pair_id}' produced empty cleaned text for text_b."
            )

        validated_pairs.append(dict(pair))

    return {
        "schema_version": schema_version,
        "dataset_name": dataset_name,
        "pairs": validated_pairs,
    }


def _prepare_mode_a_texts(pairs):
    """Prepare cleaned texts for Mode A without calling external translation."""
    prepared = []
    for pair in pairs:
        pair_id = pair["pair_id"]
        cleaned_a = clean_text(pair["text_a"])
        cleaned_b = clean_text(pair["text_b"])
        if not cleaned_a:
            raise EvaluationError(f"Pair '{pair_id}' produced empty cleaned text for text_a.")
        if not cleaned_b:
            raise EvaluationError(f"Pair '{pair_id}' produced empty cleaned text for text_b.")
        prepared.append(
            {
                "pair": pair,
                "eval_text_a": pair["text_a"],
                "eval_text_b": pair["text_b"],
                "cleaned_a": cleaned_a,
                "cleaned_b": cleaned_b,
                "status_a": "original",
                "status_b": "original",
                "used_fallback": False,
                "eligible": True,
            }
        )
    return prepared, {
        "mode": MODE_ORIGINAL,
        "total_texts": len(pairs) * 2,
        "non_english_texts_sent": 0,
        "translated_count": 0,
        "skipped_known_english_count": 0,
        "skipped_by_translator_count": 0,
        "fallback_count": 0,
        "failure_reasons": {},
        "eligible_pair_count": len(pairs),
        "incomplete_pair_ids": [],
        "translation_complete": None,
    }


def _prepare_mode_b_texts(pairs, translate_fn):
    """Translate only non-English entries via translate_fn and track pair eligibility."""
    non_en_slots = []
    known_en_count = 0
    for pair_pos, pair in enumerate(pairs):
        if pair["language_a"] != "en":
            non_en_slots.append((pair_pos, "a", pair["text_a"]))
        else:
            known_en_count += 1
        if pair["language_b"] != "en":
            non_en_slots.append((pair_pos, "b", pair["text_b"]))
        else:
            known_en_count += 1

    slot_results = {}
    if non_en_slots:
        records_to_translate = [slot[2] for slot in non_en_slots]
        summary = translate_fn(records_to_translate)
        if (
            summary is None
            or not hasattr(summary, "results")
            or len(summary.results) != len(non_en_slots)
        ):
            raise EvaluationError(
                "Translation result count does not match non-English benchmark text count."
            )
        for expected_idx, ((pair_pos, side, expected_text), res) in enumerate(
            zip(non_en_slots, summary.results)
        ):
            if res.index != expected_idx or res.original_text != expected_text:
                raise EvaluationError(
                    f"TranslationResult alignment mismatch at slot {expected_idx} "
                    f"(got index={res.index})."
                )
            slot_results[(pair_pos, side)] = res
        translated_count = summary.translated_count
        skipped_by_translator = summary.skipped_count
        fallback_count = summary.fallback_count
        failure_reasons = dict(summary.failure_reasons)
    else:
        translated_count = 0
        skipped_by_translator = 0
        fallback_count = 0
        failure_reasons = {}

    prepared = []
    incomplete_pair_ids = []
    eligible_pair_count = 0

    for pair_pos, pair in enumerate(pairs):
        pair_id = pair["pair_id"]
        if pair["language_a"] == "en":
            text_a_for_eval = pair["text_a"]
            status_a = "skipped_known_english"
            ok_a = True
            fallback_a = False
        else:
            res_a = slot_results[(pair_pos, "a")]
            text_a_for_eval = res_a.translated_text
            status_a = res_a.status
            fallback_a = bool(res_a.used_fallback)
            ok_a = (not fallback_a) and status_a in (STATUS_TRANSLATED, STATUS_SKIPPED_ENGLISH)

        if pair["language_b"] == "en":
            text_b_for_eval = pair["text_b"]
            status_b = "skipped_known_english"
            ok_b = True
            fallback_b = False
        else:
            res_b = slot_results[(pair_pos, "b")]
            text_b_for_eval = res_b.translated_text
            status_b = res_b.status
            fallback_b = bool(res_b.used_fallback)
            ok_b = (not fallback_b) and status_b in (STATUS_TRANSLATED, STATUS_SKIPPED_ENGLISH)

        used_fallback = fallback_a or fallback_b
        eligible = ok_a and ok_b

        if eligible:
            cleaned_a = clean_text(text_a_for_eval)
            cleaned_b = clean_text(text_b_for_eval)
            if not cleaned_a:
                raise EvaluationError(
                    f"Pair '{pair_id}' produced empty cleaned text for translated text_a."
                )
            if not cleaned_b:
                raise EvaluationError(
                    f"Pair '{pair_id}' produced empty cleaned text for translated text_b."
                )
            eligible_pair_count += 1
        else:
            cleaned_a = ""
            cleaned_b = ""
            incomplete_pair_ids.append(pair_id)

        prepared.append(
            {
                "pair": pair,
                "eval_text_a": text_a_for_eval if eligible else "",
                "eval_text_b": text_b_for_eval if eligible else "",
                "cleaned_a": cleaned_a,
                "cleaned_b": cleaned_b,
                "status_a": status_a,
                "status_b": status_b,
                "used_fallback": used_fallback,
                "eligible": eligible,
            }
        )

    coverage = {
        "mode": MODE_TRANSLATION_ASSISTED,
        "total_texts": len(pairs) * 2,
        "non_english_texts_sent": len(non_en_slots),
        "translated_count": translated_count,
        "skipped_known_english_count": known_en_count,
        "skipped_by_translator_count": skipped_by_translator,
        "fallback_count": fallback_count,
        "failure_reasons": failure_reasons,
        "eligible_pair_count": eligible_pair_count,
        "incomplete_pair_ids": incomplete_pair_ids,
        "translation_complete": len(incomplete_pair_ids) == 0,
    }
    return prepared, coverage


def _score_eligible_pairs(prepared_entries, encode_fn, similarity_fn=cosine_similarity):
    """Embed unique cleaned texts once and compute validated cosine scores per pair."""
    eligible_entries = [entry for entry in prepared_entries if entry["eligible"]]
    if not eligible_entries:
        return [], None

    unique_texts = list(
        dict.fromkeys(
            text
            for entry in eligible_entries
            for text in (entry["cleaned_a"], entry["cleaned_b"])
        )
    )
    index_by_text = {text: idx for idx, text in enumerate(unique_texts)}

    embeddings = _generate_validated_embeddings(unique_texts, encode_fn)
    emb_array = np.asarray(embeddings, dtype=float)
    embedding_dim = int(emb_array.shape[1])

    sim_matrix = _compute_validated_similarity(
        embeddings,
        expected_count=len(unique_texts),
        similarity_fn=similarity_fn,
    )
    sim_matrix = _normalize_identical_cleaned_similarity(sim_matrix, unique_texts)

    # Optional domain-normalized view for unique texts containing expanded abbreviations
    norm_unique_eval = []
    norm_changed_pairs = []
    for entry in eligible_entries:
        na = clean_text(normalize_domain_terminology(entry["eval_text_a"]))
        nb = clean_text(normalize_domain_terminology(entry["eval_text_b"]))
        norm_unique_eval.append((na, nb))
        if na != entry["cleaned_a"]:
            norm_changed_pairs.append(na)
        if nb != entry["cleaned_b"]:
            norm_changed_pairs.append(nb)

    norm_scores_by_text = {}
    unique_norm_texts = list(dict.fromkeys(norm_changed_pairs))
    if unique_norm_texts:
        try:
            norm_sub = _generate_validated_embeddings(unique_norm_texts, encode_fn)
            norm_sub_arr = np.asarray(norm_sub, dtype=float)
            if norm_sub_arr.ndim == 2 and norm_sub_arr.shape == (len(unique_norm_texts), embedding_dim):
                all_norm_texts = unique_texts + unique_norm_texts
                all_norm_embs = np.vstack([emb_array, norm_sub_arr])
                norm_idx = {t: idx for idx, t in enumerate(all_norm_texts)}
                full_norm_sim = _compute_validated_similarity(
                    all_norm_embs,
                    expected_count=len(all_norm_texts),
                    similarity_fn=similarity_fn,
                )
                norm_scores_by_text = (norm_idx, full_norm_sim)
        except (PipelineExecutionError, ValueError, TypeError):
            norm_scores_by_text = {}

    scored_entries = []
    for entry, (na, nb) in zip(eligible_entries, norm_unique_eval):
        idx_a = index_by_text[entry["cleaned_a"]]
        idx_b = index_by_text[entry["cleaned_b"]]
        score = float(sim_matrix[idx_a][idx_b])
        if idx_a == idx_b and (1.0 - SCORE_OVERSHOOT_TOLERANCE) <= score <= 1.0:
            score = 1.0
        norm_score = None
        if norm_scores_by_text and (na != entry["cleaned_a"] or nb != entry["cleaned_b"]):
            n_idx, n_sim = norm_scores_by_text
            norm_score = float(n_sim[n_idx[na]][n_idx[nb]])
        hybrid_res = analyze_pair(
            entry["eval_text_a"],
            entry["eval_text_b"],
            score,
            language_a=entry["pair"]["language_a"],
            language_b=entry["pair"]["language_b"],
            normalized_semantic_score=norm_score,
        )
        scored_entries.append(
            {
                **entry,
                "score": score,
                "hybrid_score": hybrid_res.hybrid_score,
                "risk_flags": list(hybrid_res.risk_flags),
                "human_review_recommended": hybrid_res.human_review_recommended,
                "candidate_review_recommended": hybrid_res.candidate_review_recommended,
                "candidate_review_reason": hybrid_res.candidate_review_reason,
            }
        )

    if len(scored_entries) != len(eligible_entries):
        raise EvaluationError("Scored pair count does not match eligible pair count.")

    return scored_entries, embedding_dim


def _metrics_to_dict(metrics):
    """Serialize EvaluationMetrics cleanly with explicit support and undefined markers."""
    return {
        "threshold": metrics.threshold,
        "tp": metrics.counts.tp,
        "fp": metrics.counts.fp,
        "tn": metrics.counts.tn,
        "fn": metrics.counts.fn,
        "total": metrics.counts.total,
        "positive_support": metrics.counts.tp + metrics.counts.fn,
        "negative_support": metrics.counts.tn + metrics.counts.fp,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "accuracy": metrics.accuracy,
        "fpr": metrics.fpr,
        "fnr": metrics.fnr,
        "undefined_metrics": list(metrics.undefined_metrics),
    }


def run_benchmark_evaluation(
    dataset_path=DEFAULT_DATASET_PATH,
    allow_external_translation=False,
    seed=42,
    model_name=DEFAULT_MODEL_NAME,
    model_loader=None,
    encode_fn=None,
    similarity_fn=None,
    translate_fn=None,
):
    """Execute Mode A or Mode B evaluation and return a structured report dictionary."""
    dataset = load_benchmark_dataset(dataset_path)
    pairs = dataset["pairs"]
    mode = MODE_TRANSLATION_ASSISTED if allow_external_translation else MODE_ORIGINAL

    if allow_external_translation:
        effective_translate_fn = translate_fn or (
            lambda recs: translate_records(recs, consent_enabled=True)
        )
        prepared_entries, coverage = _prepare_mode_b_texts(pairs, effective_translate_fn)
    else:
        prepared_entries, coverage = _prepare_mode_a_texts(pairs)

    if encode_fn is None:
        active_model_loader = load_sentence_transformer if model_loader is None else model_loader
        model = active_model_loader(model_name)
        active_encode_fn = model.encode
    else:
        active_encode_fn = encode_fn

    active_similarity_fn = cosine_similarity if similarity_fn is None else similarity_fn
    scored_entries, embedding_dim = _score_eligible_pairs(
        prepared_entries,
        encode_fn=active_encode_fn,
        similarity_fn=active_similarity_fn,
    )

    evaluated_count = len(scored_entries)
    total_pairs = len(pairs)
    evaluation_complete = (
        evaluated_count == total_pairs
        and (not allow_external_translation or bool(coverage["translation_complete"]))
    )

    if scored_entries:
        labels = [entry["pair"]["label"] for entry in scored_entries]
        scores = [entry["score"] for entry in scored_entries]
        categories = [entry["pair"]["category"] for entry in scored_entries]
        lang_pairs = [
            f"{entry['pair']['language_a']}-{entry['pair']['language_b']}"
            for entry in scored_entries
        ]

        sweep_entries = evaluate_threshold_sweep(
            labels,
            scores,
            thresholds=DEFAULT_EVALUATION_THRESHOLDS,
            categories=categories,
        )
        sweep_dict = [
            {
                "threshold": entry.threshold,
                "overall": _metrics_to_dict(entry.overall),
                "by_category": {
                    cat: _metrics_to_dict(cat_metrics)
                    for cat, cat_metrics in entry.by_category.items()
                },
            }
            for entry in sweep_entries
        ]

        default_sweep = next(
            entry for entry in sweep_entries if abs(entry.threshold - APP_DEFAULT_THRESHOLD) < 1e-9
        )
        category_at_default = {
            cat: _metrics_to_dict(cat_metrics)
            for cat, cat_metrics in default_sweep.by_category.items()
        }
        lang_at_default = {
            lp: _metrics_to_dict(lp_metrics)
            for lp, lp_metrics in evaluate_by_category(
                labels,
                scores,
                lang_pairs,
                APP_DEFAULT_THRESHOLD,
            ).items()
        }

        hybrid_scores = [entry["hybrid_score"] for entry in scored_entries]
        hybrid_sweep_entries = evaluate_threshold_sweep(
            labels,
            hybrid_scores,
            thresholds=DEFAULT_EVALUATION_THRESHOLDS,
            categories=categories,
        )
        hybrid_sweep_dict = [
            {
                "threshold": entry.threshold,
                "overall": _metrics_to_dict(entry.overall),
                "by_category": {
                    cat: _metrics_to_dict(cat_metrics)
                    for cat, cat_metrics in entry.by_category.items()
                },
            }
            for entry in hybrid_sweep_entries
        ]
        hybrid_default_sweep = next(
            entry for entry in hybrid_sweep_entries if abs(entry.threshold - APP_DEFAULT_THRESHOLD) < 1e-9
        )
        hybrid_category_at_default = {
            cat: _metrics_to_dict(cat_metrics)
            for cat, cat_metrics in hybrid_default_sweep.by_category.items()
        }
        hybrid_lang_at_default = {
            lp: _metrics_to_dict(lp_metrics)
            for lp, lp_metrics in evaluate_by_category(
                labels,
                hybrid_scores,
                lang_pairs,
                APP_DEFAULT_THRESHOLD,
            ).items()
        }

        sem_overall_075 = _metrics_to_dict(default_sweep.overall)
        hyb_overall_075 = _metrics_to_dict(hybrid_default_sweep.overall)
        hybrid_comparison_summary = {
            "threshold": APP_DEFAULT_THRESHOLD,
            "semantic_only_overall": sem_overall_075,
            "hybrid_overall": hyb_overall_075,
            "flagged_pair_count": sum(1 for entry in scored_entries if entry["risk_flags"]),
            "human_review_count": sum(
                1 for entry in scored_entries if entry["human_review_recommended"]
            ),
            "candidate_review_count": sum(
                1 for entry in scored_entries if entry.get("candidate_review_recommended")
            ),
            "candidate_review_tp": sum(
                1
                for entry in scored_entries
                if entry.get("candidate_review_recommended") and entry["pair"]["label"] == 1
            ),
            "candidate_review_fp": sum(
                1
                for entry in scored_entries
                if entry.get("candidate_review_recommended") and entry["pair"]["label"] == 0
            ),
            "key_categories": {
                cat: {
                    "semantic_only": category_at_default[cat],
                    "hybrid": hybrid_category_at_default[cat],
                }
                for cat in (
                    "hard_negative_entity_numeric",
                    "hard_negative_lexical",
                    "semantic_paraphrase",
                    "multilingual_equivalent",
                    "multilingual_non_equivalent",
                )
                if cat in category_at_default and cat in hybrid_category_at_default
            },
        }
    else:
        sweep_dict = []
        category_at_default = {}
        lang_at_default = {}
        hybrid_sweep_dict = []
        hybrid_category_at_default = {}
        hybrid_lang_at_default = {}
        hybrid_comparison_summary = {}

    scored_by_id = {entry["pair"]["pair_id"]: entry for entry in scored_entries}
    per_pair_results = []
    for entry in prepared_entries:
        pair = entry["pair"]
        pair_id = pair["pair_id"]
        scored = scored_by_id.get(pair_id)
        score = scored["score"] if scored is not None else None
        predicted = (score >= APP_DEFAULT_THRESHOLD) if score is not None else None
        hybrid_score = scored["hybrid_score"] if scored is not None else None
        hybrid_predicted = (
            (hybrid_score >= APP_DEFAULT_THRESHOLD) if hybrid_score is not None else None
        )
        per_pair_results.append(
            {
                "pair_id": pair_id,
                "category": pair["category"],
                "language_a": pair["language_a"],
                "language_b": pair["language_b"],
                "label": pair["label"],
                "eligible": entry["eligible"],
                "score": score,
                "predicted_at_0_75": predicted,
                "hybrid_score": hybrid_score,
                "hybrid_predicted_at_0_75": hybrid_predicted,
                "risk_flags": scored["risk_flags"] if scored is not None else [],
                "human_review_recommended": (
                    scored["human_review_recommended"] if scored is not None else False
                ),
                "candidate_review_recommended": (
                    scored.get("candidate_review_recommended", False) if scored is not None else False
                ),
                "candidate_review_reason": (
                    scored.get("candidate_review_reason", "") if scored is not None else ""
                ),
                "translation_status_a": entry["status_a"],
                "translation_status_b": entry["status_b"],
                "used_fallback": entry["used_fallback"],
            }
        )

    errors = []
    if not evaluation_complete:
        errors.append(
            f"Incomplete evaluation: scored {evaluated_count} of {total_pairs} pairs "
            f"(incomplete pair IDs: {coverage['incomplete_pair_ids']})."
        )

    return {
        "dataset_name": dataset["dataset_name"],
        "schema_version": dataset["schema_version"],
        "model_name": model_name,
        "embedding_dim": embedding_dim,
        "mode": mode,
        "untranslated_notice": (
            "Mode A evaluates original untranslated text (including Hindi and Marathi)."
            if mode == MODE_ORIGINAL
            else None
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "app_default_threshold": APP_DEFAULT_THRESHOLD,
        "total_pairs": total_pairs,
        "evaluated_count": evaluated_count,
        "evaluation_complete": evaluation_complete,
        "translation_coverage": coverage,
        "threshold_sweep": sweep_dict,
        "category_metrics_at_0_75": category_at_default,
        "language_pair_metrics_at_0_75": lang_at_default,
        "hybrid_threshold_sweep": hybrid_sweep_dict,
        "hybrid_category_metrics_at_0_75": hybrid_category_at_default,
        "hybrid_language_pair_metrics_at_0_75": hybrid_lang_at_default,
        "hybrid_comparison_summary": hybrid_comparison_summary,
        "per_pair_results": per_pair_results,
        "errors": errors,
    }


def _fmt_metric(metric_dict, field_name):
    """Format a metric float or return 'N/A' when its denominator was zero."""
    if field_name in metric_dict["undefined_metrics"]:
        return "N/A"
    return f"{metric_dict[field_name]:.3f}"


def format_console_report(report):
    """Format a concise human-readable benchmark report."""
    lines = [
        "=== DupDetector AI Semantic Evaluation Report ===",
        f"Dataset        : {report['dataset_name']} (schema v{report['schema_version']}, {report['total_pairs']} pairs)",
        f"Model          : {report['model_name']} (embedding_dim={report['embedding_dim']})",
        f"Mode           : {report['mode']}"
        + (" [UNTRANSLATED]" if report["mode"] == MODE_ORIGINAL else " [TRANSLATION-ASSISTED]"),
        f"Evaluated      : {report['evaluated_count']}/{report['total_pairs']} (complete={report['evaluation_complete']})",
    ]
    if report.get("untranslated_notice"):
        lines.append(f"Notice         : {report['untranslated_notice']}")

    cov = report["translation_coverage"]
    if report["mode"] == MODE_TRANSLATION_ASSISTED:
        lines.append(
            f"Translation    : sent={cov['non_english_texts_sent']}, "
            f"translated={cov['translated_count']}, "
            f"skipped_en={cov['skipped_known_english_count']}, "
            f"fallback={cov['fallback_count']}, "
            f"incomplete_pairs={len(cov['incomplete_pair_ids'])}"
        )
        if cov["incomplete_pair_ids"]:
            lines.append(f"Incomplete IDs : {', '.join(cov['incomplete_pair_ids'])}")
        if cov["failure_reasons"]:
            lines.append(f"Failure Reasons: {cov['failure_reasons']}")

    if report["errors"]:
        for err in report["errors"]:
            lines.append(f"WARNING        : {err}")

    if report["threshold_sweep"]:
        lines.append("")
        lines.append("--- Threshold Sweep (Overall) ---")
        lines.append(
            f"{'Thresh':>6}  {'TP':>3} {'FP':>3} {'TN':>3} {'FN':>3}  "
            f"{'Prec':>6} {'Rec':>6} {'F1':>6} {'Acc':>6} {'FPR':>6} {'FNR':>6}  Undefined"
        )
        for entry in report["threshold_sweep"]:
            m = entry["overall"]
            marker = "*" if abs(entry["threshold"] - APP_DEFAULT_THRESHOLD) < 1e-9 else " "
            undef = ", ".join(m["undefined_metrics"]) if m["undefined_metrics"] else "-"
            lines.append(
                f"{entry['threshold']:>5.2f}{marker} {m['tp']:>3} {m['fp']:>3} {m['tn']:>3} {m['fn']:>3}  "
                f"{_fmt_metric(m, 'precision'):>6} {_fmt_metric(m, 'recall'):>6} "
                f"{_fmt_metric(m, 'f1'):>6} {_fmt_metric(m, 'accuracy'):>6} "
                f"{_fmt_metric(m, 'fpr'):>6} {_fmt_metric(m, 'fnr'):>6}  {undef}"
            )

    def _append_slice_table(title, slice_map):
        if not slice_map:
            return
        lines.append("")
        lines.append(f"--- {title} (at threshold {APP_DEFAULT_THRESHOLD:.2f}) ---")
        lines.append(
            f"{'Slice':<30} {'Pos':>3} {'Neg':>3}  {'TP':>3} {'FP':>3} {'TN':>3} {'FN':>3}  "
            f"{'Prec':>6} {'Rec':>6} {'F1':>6} {'FPR':>6} {'FNR':>6}  Undefined"
        )
        for name, m in slice_map.items():
            undef = ", ".join(m["undefined_metrics"]) if m["undefined_metrics"] else "-"
            lines.append(
                f"{name:<30} {m['positive_support']:>3} {m['negative_support']:>3}  "
                f"{m['tp']:>3} {m['fp']:>3} {m['tn']:>3} {m['fn']:>3}  "
                f"{_fmt_metric(m, 'precision'):>6} {_fmt_metric(m, 'recall'):>6} "
                f"{_fmt_metric(m, 'f1'):>6} {_fmt_metric(m, 'fpr'):>6} "
                f"{_fmt_metric(m, 'fnr'):>6}  {undef}"
            )

    _append_slice_table("By Category", report["category_metrics_at_0_75"])
    _append_slice_table("By Language Combination", report["language_pair_metrics_at_0_75"])

    if report.get("hybrid_threshold_sweep"):
        lines.append("")
        lines.append("--- Hybrid Threshold Sweep (Overall) ---")
        lines.append(
            f"{'Thresh':>6}  {'TP':>3} {'FP':>3} {'TN':>3} {'FN':>3}  "
            f"{'Prec':>6} {'Rec':>6} {'F1':>6} {'Acc':>6} {'FPR':>6} {'FNR':>6}  Undefined"
        )
        for entry in report["hybrid_threshold_sweep"]:
            m = entry["overall"]
            marker = "*" if abs(entry["threshold"] - APP_DEFAULT_THRESHOLD) < 1e-9 else " "
            undef = ", ".join(m["undefined_metrics"]) if m["undefined_metrics"] else "-"
            lines.append(
                f"{entry['threshold']:>5.2f}{marker} {m['tp']:>3} {m['fp']:>3} {m['tn']:>3} {m['fn']:>3}  "
                f"{_fmt_metric(m, 'precision'):>6} {_fmt_metric(m, 'recall'):>6} "
                f"{_fmt_metric(m, 'f1'):>6} {_fmt_metric(m, 'accuracy'):>6} "
                f"{_fmt_metric(m, 'fpr'):>6} {_fmt_metric(m, 'fnr'):>6}  {undef}"
            )
        _append_slice_table("Hybrid By Category", report["hybrid_category_metrics_at_0_75"])
        _append_slice_table("Hybrid By Language Combination", report["hybrid_language_pair_metrics_at_0_75"])

        summary = report.get("hybrid_comparison_summary") or {}
        if summary:
            lines.append("")
            lines.append(
                f"--- Semantic-Only vs Hybrid Summary (at {APP_DEFAULT_THRESHOLD:.2f}) ---"
            )
            lines.append(
                f"Risk-flagged pairs: {summary['flagged_pair_count']}/{report['evaluated_count']} | "
                f"Human-review recommended: {summary['human_review_count']}/{report['evaluated_count']} | "
                f"Candidate review (sub-threshold): {summary.get('candidate_review_count', 0)} "
                f"(TP={summary.get('candidate_review_tp', 0)}, FP={summary.get('candidate_review_fp', 0)})"
            )
            for label_name, sem_m, hyb_m in [
                ("OVERALL", summary["semantic_only_overall"], summary["hybrid_overall"]),
            ] + [
                (cat, pair_m["semantic_only"], pair_m["hybrid"])
                for cat, pair_m in summary.get("key_categories", {}).items()
            ]:
                lines.append(
                    f"{label_name:<30} "
                    f"Sem[P={_fmt_metric(sem_m, 'precision')} R={_fmt_metric(sem_m, 'recall')} F1={_fmt_metric(sem_m, 'f1')} FPR={_fmt_metric(sem_m, 'fpr')}] -> "
                    f"Hyb[P={_fmt_metric(hyb_m, 'precision')} R={_fmt_metric(hyb_m, 'recall')} F1={_fmt_metric(hyb_m, 'f1')} FPR={_fmt_metric(hyb_m, 'fpr')}]"
                )

    if report["per_pair_results"]:
        lines.append("")
        lines.append(f"--- Per-Pair Scores (at threshold {APP_DEFAULT_THRESHOLD:.2f}) ---")
        lines.append(f"{'Pair ID':<14} {'Category':<29} {'Lang':<5} {'Lbl':>3} {'Score':>7} {'Pred':>5}  Status")
        for item in report["per_pair_results"]:
            score_str = f"{item['score']:.4f}" if item["score"] is not None else "  N/A  "
            pred_str = (
                "  1" if item["predicted_at_0_75"] is True
                else ("  0" if item["predicted_at_0_75"] is False else " N/A")
            )
            status = (
                "OK"
                if item["eligible"]
                else f"INCOMPLETE ({item['translation_status_a']}/{item['translation_status_b']})"
            )
            lang_pair = f"{item['language_a']}-{item['language_b']}"
            lines.append(
                f"{item['pair_id']:<14} {item['category']:<29} {lang_pair:<5} "
                f"{item['label']:>3} {score_str:>7} {pred_str:>5}  {status}"
            )

    return "\n".join(lines)


def build_arg_parser():
    """Create CLI argument parser for run_evaluation.py."""
    parser = argparse.ArgumentParser(
        description="Run standalone semantic evaluation against eval/benchmark_pairs.json."
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET_PATH),
        help="Path to labelled benchmark JSON (default: eval/benchmark_pairs.json).",
    )
    parser.add_argument(
        "--allow-external-translation",
        action="store_true",
        help=(
            "Enable Mode B (translation-assisted): sends non-English benchmark texts "
            "to external Google Translate. Disabled by default (Mode A)."
        ),
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional file path to write the full structured JSON report.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=f"SentenceTransformer model name to evaluate (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Reproducibility seed recorded in report metadata (default: 42).",
    )
    return parser


def main(argv=None):
    """CLI entry point for standalone semantic evaluation."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.allow_external_translation:
        print(
            "NOTICE: --allow-external-translation is enabled. Non-English benchmark texts "
            "(language != 'en') will be sent externally to Google Translate.",
            file=sys.stderr,
        )

    try:
        report = run_benchmark_evaluation(
            dataset_path=args.dataset,
            allow_external_translation=args.allow_external_translation,
            seed=args.seed,
            model_name=args.model,
        )
    except (EvaluationError, ModelLoadError, PipelineExecutionError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1

    print(format_console_report(report))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report to: {out_path}")

    return 0 if report["evaluation_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
