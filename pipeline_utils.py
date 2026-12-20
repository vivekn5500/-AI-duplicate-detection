"""Analysis pipeline entry point with defensive validation and stage error isolation."""

import math
import numbers

import networkx as nx
import numpy as np

from hybrid_matching import (
    HybridMatchingError,
    _validate_score,
    compare_record_features,
    compute_feature_adjustment_summary,
    evaluate_candidate_review,
    extract_record_features,
    normalize_domain_terminology,
    score_pair_comparison,
)
from translation_utils import (
    STATUS_TRANSLATED,
    TranslationResult,
    TranslationSummary,
)
from upload_utils import MAX_RECORDS, UploadValidationError, validate_record_limit


SCORE_OVERSHOOT_TOLERANCE = 1e-5
SEVERITY_CRITICAL_MIN = 0.90
SEVERITY_MODERATE_MIN = 0.80


class PipelineExecutionError(RuntimeError):
    """Raised when embedding, similarity, or alignment validation fails."""


def classify_match_severity(score, is_exact_duplicate=False):
    """Classify match strength using fixed bands independent of threshold.

    - EXACT DUPLICATE: identical original record text
    - CRITICAL: score >= 0.90
    - MODERATE: 0.80 <= score < 0.90
    - LOW: score < 0.80
    """
    if is_exact_duplicate:
        return "badge-high", "EXACT DUPLICATE"
    if isinstance(score, bool) or not isinstance(score, numbers.Real):
        raise PipelineExecutionError("Similarity score must be a finite numeric value.")
    score_val = float(score)
    if not math.isfinite(score_val):
        raise PipelineExecutionError("Similarity score must be a finite numeric value.")
    if score_val >= SEVERITY_CRITICAL_MIN:
        return "badge-high", "CRITICAL"
    if score_val >= SEVERITY_MODERATE_MIN:
        return "badge-medium", "MODERATE"
    return "badge-low", "LOW"


def _validate_threshold_and_matrix(similarity_matrix, threshold, record_count=None):
    """Validate threshold in [-1.0, 1.0] and square finite 2D similarity matrix."""
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
        raise PipelineExecutionError(
            "Similarity threshold must be a finite numeric value within [-1.0, 1.0]."
        )
    threshold_val = float(threshold)
    if not math.isfinite(threshold_val) or threshold_val < -1.0 or threshold_val > 1.0:
        raise PipelineExecutionError(
            "Similarity threshold must be a finite numeric value within [-1.0, 1.0]."
        )

    if similarity_matrix is None:
        raise PipelineExecutionError("Similarity matrix must not be None.")

    try:
        raw_array = np.asarray(similarity_matrix)
    except (TypeError, ValueError) as exc:
        raise PipelineExecutionError(
            "Similarity matrix has an invalid or ragged numeric structure."
        ) from exc

    if raw_array.dtype.kind not in ("i", "u", "f"):
        raise PipelineExecutionError(
            "Similarity matrix must be a non-empty 2D numeric matrix."
        )

    try:
        sim_array = np.asarray(raw_array, dtype=float)
    except (TypeError, ValueError) as exc:
        raise PipelineExecutionError(
            "Similarity matrix contains non-numeric values."
        ) from exc

    if sim_array.ndim != 2 or sim_array.shape[0] == 0 or sim_array.shape[0] != sim_array.shape[1]:
        raise PipelineExecutionError(
            f"Similarity matrix must be a non-empty square 2D matrix, got shape {sim_array.shape}."
        )

    if not np.isfinite(sim_array).all():
        raise PipelineExecutionError(
            "Similarity matrix contains non-finite values (NaN or Infinity)."
        )

    n = sim_array.shape[0]
    if record_count is not None:
        if isinstance(record_count, bool) or not isinstance(record_count, (int, np.integer)):
            raise PipelineExecutionError("record_count must be a positive integer.")
        record_count_int = int(record_count)
        if record_count_int <= 0:
            raise PipelineExecutionError("record_count must be a positive integer.")
        if sim_array.shape != (record_count_int, record_count_int):
            raise PipelineExecutionError(
                f"Similarity matrix shape {sim_array.shape} does not match record_count ({record_count_int}, {record_count_int})."
            )

    return sim_array, threshold_val, n


def extract_threshold_pairs(similarity_matrix, threshold, record_count=None):
    """Return sorted upper-triangle (i, j, score) pairs where score >= threshold."""
    sim_array, threshold_val, n = _validate_threshold_and_matrix(
        similarity_matrix,
        threshold,
        record_count=record_count,
    )
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_array[i, j])
            if score >= threshold_val:
                pairs.append((i, j, score))
    pairs.sort(key=lambda pair: (pair[0], pair[1]))
    return pairs


def extract_conflict_review_pairs(
    similarity_matrix,
    hybrid_matrix,
    pair_analyses,
    threshold,
    record_count=None,
):
    """Return pairs meeting semantic threshold but blocked below threshold by critical conflicts."""
    sem_array, threshold_val, n = _validate_threshold_and_matrix(
        similarity_matrix,
        threshold,
        record_count=record_count,
    )
    if hybrid_matrix is None:
        return []
    hyb_array, _, _ = _validate_threshold_and_matrix(
        hybrid_matrix,
        threshold_val,
        record_count=n,
    )
    analyses = pair_analyses or {}
    blocked = []
    for i in range(n):
        for j in range(i + 1, n):
            sem_score = float(sem_array[i, j])
            hyb_score = float(hyb_array[i, j])
            if sem_score >= threshold_val and hyb_score < threshold_val:
                blocked.append(
                    {
                        "i": i,
                        "j": j,
                        "semantic_score": sem_score,
                        "hybrid_score": hyb_score,
                        "analysis": analyses.get((i, j), {}),
                    }
                )
    blocked.sort(key=lambda item: (-item["semantic_score"], item["i"], item["j"]))
    return blocked


def extract_semantic_candidate_review_pairs(
    similarity_matrix,
    hybrid_matrix,
    pair_analyses,
    threshold,
    record_count=None,
):
    """Return sub-threshold conflict-free pairs surfaced for human candidate review."""
    sem_array, threshold_val, n = _validate_threshold_and_matrix(
        similarity_matrix,
        threshold,
        record_count=record_count,
    )
    hyb_array = (
        _validate_threshold_and_matrix(hybrid_matrix, threshold_val, record_count=n)[0]
        if hybrid_matrix is not None
        else sem_array
    )
    analyses = pair_analyses or {}
    candidates = []
    for i in range(n):
        for j in range(i + 1, n):
            hyb_score = float(hyb_array[i, j])
            if hyb_score >= threshold_val:
                continue
            analysis = analyses.get((i, j))
            if not analysis:
                continue
            if analysis.get("detected_signals"):
                continue
            if analysis.get("candidate_review_recommended") or hyb_score >= 0.60:
                candidates.append(
                    {
                        "i": i,
                        "j": j,
                        "semantic_score": float(sem_array[i, j]),
                        "hybrid_score": hyb_score,
                        "reason": analysis.get(
                            "candidate_review_reason",
                            "Borderline semantic similarity with zero critical conflicts",
                        ),
                        "analysis": analysis,
                    }
                )
    candidates.sort(key=lambda item: (-item["hybrid_score"], item["i"], item["j"]))
    return candidates


def compute_connected_clusters(
    similarity_matrix,
    threshold,
    record_count=None,
    include_singletons=False,
):
    """Group record indices into deterministic connected components at or above threshold.

    Uses the same upper-triangle qualifying rule (`score >= threshold`) as graph
    construction so Tab 1 clusters stay aligned with Tab 2 graph topology.
    """
    sim_array, threshold_val, n = _validate_threshold_and_matrix(
        similarity_matrix,
        threshold,
        record_count=record_count,
    )

    graph = nx.Graph()
    graph.add_nodes_from(range(n))

    for i in range(n):
        for j in range(i + 1, n):
            if float(sim_array[i, j]) >= threshold_val:
                graph.add_edge(i, j)

    min_size = 1 if include_singletons else 2
    clusters = [
        sorted(component)
        for component in nx.connected_components(graph)
        if len(component) >= min_size
    ]
    clusters.sort(key=lambda group: group[0])
    return clusters


def validate_records_for_analysis(records, max_records=MAX_RECORDS):
    """Validate records before any translation, embedding, or similarity work."""
    if not records:
        raise UploadValidationError(
            "Input channel is empty. Please feed records or upload documents."
        )
    validate_record_limit(records, source_label="Input dataset", max_records=max_records)


def _generate_validated_embeddings(cleaned_data, encode_fn):
    """Generate embeddings and verify non-empty 2D finite output matching record count."""
    try:
        embeddings = encode_fn(cleaned_data)
    except MemoryError as exc:
        raise PipelineExecutionError(
            "Insufficient memory while generating semantic embeddings. "
            "Please reduce the number or length of records and try again."
        ) from exc
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        raise PipelineExecutionError(
            "Failed to generate semantic embeddings for the supplied records."
        ) from exc

    if embeddings is None:
        raise PipelineExecutionError(
            "Embedding generation returned no vectors."
        )

    try:
        emb_array = np.asarray(embeddings, dtype=float)
    except (TypeError, ValueError) as exc:
        raise PipelineExecutionError(
            "Embedding output has an invalid numeric structure."
        ) from exc

    if emb_array.ndim != 2 or emb_array.shape[0] != len(cleaned_data) or emb_array.shape[1] == 0:
        raise PipelineExecutionError(
            "Embedding output dimensions do not match the processed records."
        )

    if not np.isfinite(emb_array).all():
        raise PipelineExecutionError(
            "Embedding output contains non-finite values (NaN or Infinity)."
        )

    return embeddings


def _compute_validated_similarity(embeddings, expected_count, similarity_fn):
    """Compute pairwise similarity and validate (N, N) shape, finiteness, and bounds."""
    try:
        similarity_matrix = similarity_fn(embeddings)
    except MemoryError as exc:
        raise PipelineExecutionError(
            "Insufficient memory while computing similarity scores."
        ) from exc
    except (RuntimeError, ValueError, TypeError) as exc:
        raise PipelineExecutionError(
            "Failed to compute cosine similarity scores."
        ) from exc

    if similarity_matrix is None:
        raise PipelineExecutionError(
            "Similarity calculation returned no matrix."
        )

    try:
        sim_array = np.asarray(similarity_matrix, dtype=float)
    except (TypeError, ValueError) as exc:
        raise PipelineExecutionError(
            "Similarity matrix has an invalid numeric structure."
        ) from exc

    if sim_array.ndim != 2 or sim_array.shape != (expected_count, expected_count):
        raise PipelineExecutionError(
            f"Similarity matrix shape {sim_array.shape} does not match expected "
            f"({expected_count}, {expected_count})."
        )

    if not np.isfinite(sim_array).all():
        raise PipelineExecutionError(
            "Similarity matrix contains non-finite values (NaN or Infinity)."
        )

    min_score = float(sim_array.min())
    max_score = float(sim_array.max())
    if min_score < -1.0 - SCORE_OVERSHOOT_TOLERANCE or max_score > 1.0 + SCORE_OVERSHOOT_TOLERANCE:
        raise PipelineExecutionError(
            "Similarity matrix contains scores outside the valid [-1.0, 1.0] cosine range."
        )

    if min_score < -1.0 or max_score > 1.0:
        sim_array = np.clip(sim_array, -1.0, 1.0)
        return sim_array

    return similarity_matrix


def _normalize_identical_cleaned_similarity(
    similarity_matrix,
    cleaned_data,
    tolerance=SCORE_OVERSHOOT_TOLERANCE,
):
    """Snap identical-cleaned pairs within numerical tolerance of 1.0 to exact 1.0.

    Cosine similarity on float32/float64 self-identical vectors can drift slightly
    below 1.0 (e.g., 0.9999994). Only pairs with identical `cleaned_data` text
    whose symmetric entries already fall within [1.0 - tolerance, 1.0] are
    normalized to 1.0 so threshold 1.00 matches exact duplicates reliably without
    altering distinct records or ordinary similarity scores.
    """
    positions_by_text = {}
    for idx, text in enumerate(cleaned_data):
        positions_by_text.setdefault(text, []).append(idx)

    pairs_to_snap = []
    min_exact = 1.0 - tolerance
    for indices in positions_by_text.values():
        if len(indices) < 2:
            continue
        for pos_a in range(len(indices)):
            i = indices[pos_a]
            for pos_b in range(pos_a + 1, len(indices)):
                j = indices[pos_b]
                score_ij = float(similarity_matrix[i][j])
                score_ji = float(similarity_matrix[j][i])
                if (
                    min_exact <= score_ij <= 1.0
                    and min_exact <= score_ji <= 1.0
                    and (score_ij < 1.0 or score_ji < 1.0)
                ):
                    pairs_to_snap.append((i, j))

    if not pairs_to_snap:
        return similarity_matrix

    normalized = np.array(similarity_matrix, dtype=float, copy=True)
    for i, j in pairs_to_snap:
        normalized[i, j] = 1.0
        normalized[j, i] = 1.0
    return normalized


def _extract_keywords_safely(cleaned_data, keyword_fn):
    """Extract keywords per record, caching by unique cleaned text and isolating YAKE errors."""
    item_keywords = {}
    keyword_cache = {}
    for idx, text in enumerate(cleaned_data):
        if text in keyword_cache:
            item_keywords[idx] = list(keyword_cache[text])
            continue
        try:
            keywords = keyword_fn(text)
        except (ValueError, IndexError, ZeroDivisionError, RuntimeError):
            keywords = []
        normalized_keywords = list(keywords) if keywords else []
        keyword_cache[text] = normalized_keywords
        item_keywords[idx] = list(normalized_keywords)
    return item_keywords


_PAIR_METADATA_MIN_SCORE_FOR_LARGE_N = 0.55
_LARGE_DATASET_THRESHOLD = 150


def _compute_domain_normalized_similarity(
    base_embeddings,
    eval_texts,
    cleaned_data,
    clean_fn,
    encode_fn,
    similarity_fn,
):
    """Compute similarity matrix for domain-normalized texts only when terms change."""
    normalized_cleaned = [
        clean_fn(normalize_domain_terminology(raw_text))
        for raw_text in eval_texts
    ]
    changed_indices = [
        idx
        for idx, (orig, norm) in enumerate(zip(cleaned_data, normalized_cleaned))
        if norm and norm != orig
    ]
    if not changed_indices:
        return None

    try:
        base_array = np.asarray(base_embeddings, dtype=float)
        sub_embs = encode_fn([normalized_cleaned[idx] for idx in changed_indices])
        sub_array = np.asarray(sub_embs, dtype=float)
    except (RuntimeError, ValueError, TypeError, MemoryError):
        return None

    if (
        sub_array.ndim != 2
        or sub_array.shape[0] != len(changed_indices)
        or sub_array.shape[1] != base_array.shape[1]
        or not np.isfinite(sub_array).all()
    ):
        return None

    merged_embeddings = np.array(base_array, copy=True)
    for pos, idx in enumerate(changed_indices):
        merged_embeddings[idx] = sub_array[pos]

    try:
        norm_sim = _compute_validated_similarity(
            merged_embeddings,
            expected_count=len(cleaned_data),
            similarity_fn=similarity_fn,
        )
    except PipelineExecutionError:
        return None
    return _normalize_identical_cleaned_similarity(norm_sim, normalized_cleaned)


def _compute_hybrid_analysis(
    similarity_matrix,
    eval_texts,
    cleaned_data,
    domain_sim_matrix=None,
):
    """Apply hybrid critical-difference matching across upper-triangle pairs."""
    n = len(cleaned_data)
    hybrid_matrix = np.array(similarity_matrix, dtype=float, copy=True)
    pair_analyses = {}
    if n < 2:
        return hybrid_matrix, pair_analyses

    try:
        feat_cache = {}
        record_features = []
        is_short_record = []
        for text in eval_texts:
            if text not in feat_cache:
                feat_cache[text] = extract_record_features(text)
            record_features.append(feat_cache[text])
            is_short_record.append(len(text.split()) <= 6)

        light_cache = {}
        full_diff_cache = {}
        is_large = n > _LARGE_DATASET_THRESHOLD
        for i in range(n):
            text_i = eval_texts[i]
            clean_i = cleaned_data[i]
            feat_i = record_features[i]
            short_i = is_short_record[i]
            for j in range(i + 1, n):
                sem_val = _validate_score(float(similarity_matrix[i][j]))
                if clean_i == cleaned_data[j]:
                    hybrid_matrix[i, j] = sem_val
                    hybrid_matrix[j, i] = sem_val
                    continue

                text_j = eval_texts[j]
                sym_key = (text_i, text_j) if text_i <= text_j else (text_j, text_i)
                summary = light_cache.get(sym_key)
                if summary is None:
                    summary = compute_feature_adjustment_summary(
                        feat_i,
                        record_features[j],
                    )
                    light_cache[sym_key] = summary

                penalty_total, has_anchors, has_signals = summary
                norm_sem_val = None
                effective_sem = sem_val
                if not has_signals and domain_sim_matrix is not None:
                    norm_sem_val = _validate_score(float(domain_sim_matrix[i][j]))
                    if norm_sem_val > effective_sem:
                        effective_sem = norm_sem_val

                if has_signals:
                    hyb_score = max(-1.0, min(1.0, sem_val - penalty_total))
                elif has_anchors and effective_sem >= 0.60:
                    hyb_score = max(-1.0, min(1.0, effective_sem + 0.08))
                else:
                    hyb_score = effective_sem

                hybrid_matrix[i, j] = hyb_score
                hybrid_matrix[j, i] = hyb_score

                cand_flag = False
                if not has_signals and 0.15 <= hyb_score < 0.75:
                    if hyb_score >= 0.60:
                        cand_flag = True
                    elif (hyb_score >= 0.45 and not is_large) or (
                        not is_large and short_i and is_short_record[j]
                    ):
                        cand_flag, _ = evaluate_candidate_review(
                            text_i,
                            text_j,
                            hyb_score,
                            False,
                        )

                needs_record = (
                    has_signals
                    or (0.60 <= effective_sem < 0.85)
                    or cand_flag
                    or abs(hyb_score - sem_val) > 1e-9
                )
                if needs_record and (
                    not is_large
                    or sem_val >= _PAIR_METADATA_MIN_SCORE_FOR_LARGE_N
                    or hyb_score >= _PAIR_METADATA_MIN_SCORE_FOR_LARGE_N
                ):
                    dir_key = (text_i, text_j)
                    full_pair = full_diff_cache.get(dir_key)
                    if full_pair is None:
                        full_pair = compare_record_features(feat_i, record_features[j])
                        full_diff_cache[dir_key] = full_pair
                    signals, anchors = full_pair
                    res = score_pair_comparison(
                        signals,
                        anchors,
                        sem_val,
                        is_cleaned_identical=False,
                        normalized_semantic_score=norm_sem_val,
                        text_a=text_i,
                        text_b=text_j,
                    )
                    pair_analyses[(i, j)] = {
                        "semantic_score": float(res.semantic_score),
                        "hybrid_score": float(res.hybrid_score),
                        "detected_signals": [
                            {
                                "signal_type": sig.signal_type,
                                "severity": sig.severity,
                                "detail_a": sig.detail_a,
                                "detail_b": sig.detail_b,
                                "penalty": float(sig.penalty),
                                "explanation": sig.explanation,
                            }
                            for sig in res.detected_signals
                        ],
                        "risk_flags": list(res.risk_flags),
                        "human_review_recommended": bool(res.human_review_recommended),
                        "candidate_review_recommended": bool(res.candidate_review_recommended),
                        "candidate_review_reason": res.candidate_review_reason,
                    }
    except HybridMatchingError as exc:
        raise PipelineExecutionError(
            "Failed to perform hybrid semantic critical-difference analysis."
        ) from exc

    return hybrid_matrix, pair_analyses


def _validate_source_record_indices(source_record_indices, record_count):
    """Validate optional mapping from input record position to original source row index."""
    if source_record_indices is None:
        return None
    try:
        indices = list(source_record_indices)
    except TypeError as exc:
        raise PipelineExecutionError(
            "source_record_indices must be an iterable of non-negative integers."
        ) from exc
    if len(indices) != record_count:
        raise PipelineExecutionError(
            "Source record index count does not match the input record count."
        )
    validated = []
    for idx in indices:
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)) or int(idx) < 0:
            raise PipelineExecutionError(
                "Source record indices must be non-negative integers."
            )
        validated.append(int(idx))
    return validated


def run_analysis_pipeline(
    records,
    translate_fn,
    clean_fn,
    encode_fn,
    similarity_fn,
    keyword_fn,
    max_records=MAX_RECORDS,
    progress_callback=None,
    batch_translate_fn=None,
    source_record_indices=None,
):
    """Execute translation, cleaning, embedding, similarity, and YAKE preserving order.

    Rejects datasets exceeding max_records before any expensive processing runs.
    Preserves every surviving input record (including exact duplicates) and tracks
    their zero-based original positions in `record_indices` (mapped through
    `source_record_indices` when supplied, e.g. for CSV datasets).
    """
    validate_records_for_analysis(records, max_records=max_records)
    validated_source_indices = _validate_source_record_indices(
        source_record_indices,
        len(records),
    )

    def report(message):
        if progress_callback is not None:
            progress_callback(message)

    report("🔄 Translating and normalising input channels...")
    if batch_translate_fn is not None:
        translation_summary = batch_translate_fn(records)
        if (
            translation_summary is None
            or not hasattr(translation_summary, "results")
            or len(translation_summary.results) != len(records)
        ):
            raise PipelineExecutionError(
                "Translation result count does not match the input record count."
            )
        translated_pairs = [
            (res.original_text, res.translated_text)
            for res in translation_summary.results
        ]
    else:
        results = []
        translated_pairs = []
        for idx, item in enumerate(records):
            translated = translate_fn(item)
            results.append(
                TranslationResult(
                    index=idx,
                    original_text=item,
                    translated_text=translated,
                    status=STATUS_TRANSLATED,
                    was_skipped=False,
                    used_fallback=False,
                    failure_reason=None,
                )
            )
            translated_pairs.append((item, translated))
        translation_summary = TranslationSummary(
            total=len(results),
            translated_count=len(results),
            skipped_count=0,
            fallback_count=0,
            failure_reasons={},
            results=results,
        )

    cleaned_data = []
    original_data = []
    eval_texts = []
    record_indices = []

    for idx, (item, translated) in enumerate(translated_pairs):
        cleaned = clean_fn(translated)
        if cleaned:
            cleaned_data.append(cleaned)
            original_data.append(item)
            eval_text = translated if isinstance(translated, str) and translated.strip() else item
            eval_texts.append(eval_text)
            mapped_idx = (
                validated_source_indices[idx]
                if validated_source_indices is not None
                else idx
            )
            record_indices.append(mapped_idx)

    if not cleaned_data:
        return {
            "embeddings": None,
            "similarity_matrix": None,
            "hybrid_matrix": None,
            "pair_analyses": {},
            "cleaned_data": [],
            "original_data": [],
            "record_indices": [],
            "keywords": {},
            "translation_summary": translation_summary,
        }

    report("🧼 Cleaning and normalizing input records...")
    report(f"🧠 Generating multilingual neural embeddings ({len(cleaned_data)} records)...")
    embeddings = _generate_validated_embeddings(cleaned_data, encode_fn)

    report("📊 Computing cosine similarity matrices...")
    similarity_matrix = _compute_validated_similarity(
        embeddings,
        expected_count=len(cleaned_data),
        similarity_fn=similarity_fn,
    )
    similarity_matrix = _normalize_identical_cleaned_similarity(
        similarity_matrix,
        cleaned_data,
    )

    report("🛡️ Running hybrid critical-difference analysis...")
    domain_sim_matrix = _compute_domain_normalized_similarity(
        embeddings,
        eval_texts,
        cleaned_data,
        clean_fn,
        encode_fn,
        similarity_fn,
    )
    hybrid_matrix, pair_analyses = _compute_hybrid_analysis(
        similarity_matrix,
        eval_texts,
        cleaned_data,
        domain_sim_matrix=domain_sim_matrix,
    )
    hybrid_matrix = _normalize_identical_cleaned_similarity(
        hybrid_matrix,
        cleaned_data,
    )

    report("🔑 Extracting semantic keywords via YAKE...")
    item_keywords = _extract_keywords_safely(cleaned_data, keyword_fn)

    return {
        "embeddings": embeddings,
        "similarity_matrix": similarity_matrix,
        "hybrid_matrix": hybrid_matrix,
        "pair_analyses": pair_analyses,
        "cleaned_data": cleaned_data,
        "original_data": original_data,
        "record_indices": record_indices,
        "keywords": item_keywords,
        "translation_summary": translation_summary,
    }
