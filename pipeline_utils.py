"""Analysis pipeline entry point with defensive validation and stage error isolation."""

import math
import numbers

import networkx as nx
import numpy as np

from translation_utils import (
    STATUS_TRANSLATED,
    TranslationResult,
    TranslationSummary,
)
from upload_utils import MAX_RECORDS, UploadValidationError, validate_record_limit


SCORE_OVERSHOOT_TOLERANCE = 1e-5


class PipelineExecutionError(RuntimeError):
    """Raised when embedding, similarity, or alignment validation fails."""


def compute_connected_clusters(
    similarity_matrix,
    threshold,
    record_count=None,
    include_singletons=False,
):
    """Group record indices into deterministic connected components above threshold.

    Uses the same upper-triangle qualifying rule (`score > threshold`) as graph
    construction so Tab 1 clusters stay aligned with Tab 2 graph topology.
    """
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

    graph = nx.Graph()
    graph.add_nodes_from(range(n))

    for i in range(n):
        for j in range(i + 1, n):
            if float(sim_array[i, j]) > threshold_val:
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
):
    """Execute translation, cleaning, embedding, similarity, and YAKE preserving order.

    Rejects datasets exceeding max_records before any expensive processing runs.
    Preserves every surviving input record (including exact duplicates) and tracks
    their zero-based input positions in `record_indices`.
    """
    validate_records_for_analysis(records, max_records=max_records)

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
    record_indices = []

    for idx, (item, translated) in enumerate(translated_pairs):
        cleaned = clean_fn(translated)
        if cleaned:
            cleaned_data.append(cleaned)
            original_data.append(item)
            record_indices.append(idx)

    if not cleaned_data:
        return {
            "embeddings": None,
            "similarity_matrix": None,
            "cleaned_data": [],
            "original_data": [],
            "record_indices": [],
            "keywords": {},
            "translation_summary": translation_summary,
        }

    report("🧼 Cleaning and normalizing input records...")
    report("🧠 Generating S-BERT neural embeddings (384-dimensional)...")
    embeddings = _generate_validated_embeddings(cleaned_data, encode_fn)

    report("📊 Computing cosine similarity matrices...")
    similarity_matrix = _compute_validated_similarity(
        embeddings,
        expected_count=len(cleaned_data),
        similarity_fn=similarity_fn,
    )

    report("🔑 Extracting semantic keywords via YAKE...")
    item_keywords = _extract_keywords_safely(cleaned_data, keyword_fn)

    return {
        "embeddings": embeddings,
        "similarity_matrix": similarity_matrix,
        "cleaned_data": cleaned_data,
        "original_data": original_data,
        "record_indices": record_indices,
        "keywords": item_keywords,
        "translation_summary": translation_summary,
    }
