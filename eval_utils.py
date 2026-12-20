"""Pure-Python deterministic evaluation metrics and threshold-sweep utilities.

Positive ground-truth label (`1`) denotes semantically equivalent pairs; negative
ground-truth label (`0`) denotes semantically non-equivalent pairs. Predictions
follow DupDetector AI's inclusive threshold rule (`score >= threshold`).
"""

import math
import numbers
from dataclasses import dataclass, field

import numpy as np


DEFAULT_EVALUATION_THRESHOLDS = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


class EvaluationError(ValueError):
    """Raised when evaluation labels, scores, categories, or thresholds are invalid."""


@dataclass(frozen=True)
class ConfusionCounts:
    """Binary confusion-matrix counts for a thresholded evaluation set."""

    tp: int
    fp: int
    tn: int
    fn: int
    total: int


@dataclass(frozen=True)
class EvaluationMetrics:
    """Standard binary classification metrics derived from confusion counts.

    When a metric's denominator is zero, its numeric field defaults to ``0.0`` for
    backward-compatible float typing and its name is recorded in
    ``undefined_metrics`` so undefined values are not mistaken for a measured zero.
    """

    threshold: float
    counts: ConfusionCounts
    precision: float
    recall: float
    f1: float
    accuracy: float
    fpr: float
    fnr: float
    undefined_metrics: tuple[str, ...] = ()


@dataclass(frozen=True)
class ThresholdSweepEntry:
    """Evaluation summary for a single threshold candidate."""

    threshold: float
    overall: EvaluationMetrics
    by_category: dict[str, EvaluationMetrics] = field(default_factory=dict)


def _validate_binary_label(label):
    """Validate that label is strictly 0 or 1 (rejecting booleans, floats, and strings)."""
    if isinstance(label, bool) or not isinstance(label, (int, np.integer)):
        raise EvaluationError(f"Ground-truth label must be integer 0 or 1, got {label!r}.")
    label_int = int(label)
    if label_int not in (0, 1):
        raise EvaluationError(f"Ground-truth label must be 0 or 1, got {label_int!r}.")
    return label_int


def _validate_similarity_score(score):
    """Validate that a similarity score is a finite real number within [-1.0, 1.0]."""
    if isinstance(score, bool) or not isinstance(score, numbers.Real):
        raise EvaluationError(f"Similarity score must be a finite real number, got {score!r}.")
    score_val = float(score)
    if not math.isfinite(score_val) or score_val < -1.0 or score_val > 1.0:
        raise EvaluationError(
            f"Similarity score must be a finite value within [-1.0, 1.0], got {score!r}."
        )
    return score_val


def _validate_threshold(threshold):
    """Validate that a threshold is a finite real number within [-1.0, 1.0]."""
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
        raise EvaluationError(
            "Threshold must be a finite numeric value within [-1.0, 1.0]."
        )
    threshold_val = float(threshold)
    if not math.isfinite(threshold_val) or threshold_val < -1.0 or threshold_val > 1.0:
        raise EvaluationError(
            "Threshold must be a finite numeric value within [-1.0, 1.0]."
        )
    return threshold_val


def _validate_label_score_sequences(labels, scores):
    """Validate non-empty equal-length sequences of labels and similarity scores."""
    if labels is None or scores is None:
        raise EvaluationError("Labels and scores must not be None.")
    label_list = list(labels)
    score_list = list(scores)
    if len(label_list) == 0:
        raise EvaluationError("Labels and scores must not be empty.")
    if len(label_list) != len(score_list):
        raise EvaluationError(
            f"Labels length ({len(label_list)}) does not match scores length ({len(score_list)})."
        )
    validated_labels = [_validate_binary_label(label) for label in label_list]
    validated_scores = [_validate_similarity_score(score) for score in score_list]
    return validated_labels, validated_scores


def safe_divide(numerator, denominator, default=0.0):
    """Divide numerator by denominator, returning default when denominator is 0."""
    if denominator == 0:
        return float(default)
    return float(numerator) / float(denominator)


def compute_confusion_counts(labels, scores, threshold):
    """Compute TP, FP, TN, FN using inclusive thresholding (`score >= threshold`)."""
    threshold_val = _validate_threshold(threshold)
    validated_labels, validated_scores = _validate_label_score_sequences(labels, scores)

    tp = fp = tn = fn = 0
    for label, score in zip(validated_labels, validated_scores):
        predicted_positive = score >= threshold_val
        if label == 1 and predicted_positive:
            tp += 1
        elif label == 0 and predicted_positive:
            fp += 1
        elif label == 0 and not predicted_positive:
            tn += 1
        else:
            fn += 1

    return ConfusionCounts(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        total=tp + fp + tn + fn,
    )


def _validate_confusion_counts(counts):
    """Validate ConfusionCounts instance, non-negative integer fields, and total consistency."""
    if not isinstance(counts, ConfusionCounts):
        raise EvaluationError("counts must be a ConfusionCounts instance.")
    validated = {}
    for field_name in ("tp", "fp", "tn", "fn", "total"):
        value = getattr(counts, field_name)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise EvaluationError(
                f"ConfusionCounts.{field_name} must be a non-negative integer, got {value!r}."
            )
        int_val = int(value)
        if int_val < 0:
            raise EvaluationError(
                f"ConfusionCounts.{field_name} must be non-negative, got {int_val!r}."
            )
        validated[field_name] = int_val

    expected_total = validated["tp"] + validated["fp"] + validated["tn"] + validated["fn"]
    if validated["total"] != expected_total:
        raise EvaluationError(
            f"ConfusionCounts.total ({validated['total']}) does not equal "
            f"tp + fp + tn + fn ({expected_total})."
        )
    return ConfusionCounts(**validated)


def compute_metrics_from_counts(counts, threshold):
    """Calculate precision, recall, F1, accuracy, FPR, and FNR from confusion counts.

    Zero-denominator metrics fall back to ``0.0`` and their exact names are
    listed in ``undefined_metrics``:
      - ``precision``: ``tp + fp == 0``
      - ``recall``: ``tp + fn == 0``
      - ``f1``: ``2 * tp + fp + fn == 0``
      - ``accuracy``: ``total == 0``
      - ``fpr``: ``fp + tn == 0``
      - ``fnr``: ``fn + tp == 0``
    """
    threshold_val = _validate_threshold(threshold)
    validated_counts = _validate_confusion_counts(counts)

    tp = validated_counts.tp
    fp = validated_counts.fp
    tn = validated_counts.tn
    fn = validated_counts.fn
    total = validated_counts.total

    denominators = {
        "precision": tp + fp,
        "recall": tp + fn,
        "f1": (2 * tp) + fp + fn,
        "accuracy": total,
        "fpr": fp + tn,
        "fnr": fn + tp,
    }
    undefined = tuple(name for name, denom in denominators.items() if denom == 0)

    precision = safe_divide(tp, denominators["precision"], default=0.0)
    recall = safe_divide(tp, denominators["recall"], default=0.0)
    f1 = safe_divide(2 * tp, denominators["f1"], default=0.0)
    accuracy = safe_divide(tp + tn, denominators["accuracy"], default=0.0)
    fpr = safe_divide(fp, denominators["fpr"], default=0.0)
    fnr = safe_divide(fn, denominators["fnr"], default=0.0)

    return EvaluationMetrics(
        threshold=threshold_val,
        counts=validated_counts,
        precision=precision,
        recall=recall,
        f1=f1,
        accuracy=accuracy,
        fpr=fpr,
        fnr=fnr,
        undefined_metrics=undefined,
    )


def evaluate_threshold(labels, scores, threshold):
    """Evaluate binary classification metrics for labels and scores at one threshold."""
    counts = compute_confusion_counts(labels, scores, threshold)
    return compute_metrics_from_counts(counts, threshold)


def evaluate_by_category(labels, scores, categories, threshold):
    """Aggregate confusion counts and metrics separately per category name."""
    threshold_val = _validate_threshold(threshold)
    validated_labels, validated_scores = _validate_label_score_sequences(labels, scores)
    if categories is None:
        raise EvaluationError("Categories must not be None.")
    category_list = list(categories)
    if len(category_list) != len(validated_labels):
        raise EvaluationError(
            f"Categories length ({len(category_list)}) does not match labels length ({len(validated_labels)})."
        )

    grouped_indices = {}
    for idx, raw_cat in enumerate(category_list):
        if not isinstance(raw_cat, str) or not raw_cat.strip():
            raise EvaluationError(f"Category name must be a non-empty string, got {raw_cat!r}.")
        cat_name = raw_cat.strip()
        grouped_indices.setdefault(cat_name, []).append(idx)

    results = {}
    for cat_name in sorted(grouped_indices):
        indices = grouped_indices[cat_name]
        cat_labels = [validated_labels[i] for i in indices]
        cat_scores = [validated_scores[i] for i in indices]
        results[cat_name] = evaluate_threshold(cat_labels, cat_scores, threshold_val)
    return results


def evaluate_threshold_sweep(
    labels,
    scores,
    thresholds=DEFAULT_EVALUATION_THRESHOLDS,
    categories=None,
):
    """Evaluate overall and optional per-category metrics across candidate thresholds."""
    if thresholds is None:
        raise EvaluationError("Thresholds must not be None.")
    threshold_list = [_validate_threshold(t) for t in thresholds]
    if not threshold_list:
        raise EvaluationError("Thresholds must not be empty.")

    validated_labels, validated_scores = _validate_label_score_sequences(labels, scores)
    category_list = None
    if categories is not None:
        category_list = list(categories)
        if len(category_list) != len(validated_labels):
            raise EvaluationError(
                f"Categories length ({len(category_list)}) does not match labels length ({len(validated_labels)})."
            )

    entries = []
    for threshold_val in threshold_list:
        overall = evaluate_threshold(validated_labels, validated_scores, threshold_val)
        by_category = (
            evaluate_by_category(
                validated_labels,
                validated_scores,
                category_list,
                threshold_val,
            )
            if category_list is not None
            else {}
        )
        entries.append(
            ThresholdSweepEntry(
                threshold=threshold_val,
                overall=overall,
                by_category=by_category,
            )
        )
    return entries
