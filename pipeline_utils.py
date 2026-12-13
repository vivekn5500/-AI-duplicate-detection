"""Analysis pipeline entry point with defensive record-limit validation."""

from translation_utils import (
    STATUS_TRANSLATED,
    TranslationResult,
    TranslationSummary,
)
from upload_utils import MAX_RECORDS, UploadValidationError, validate_record_limit


def validate_records_for_analysis(records, max_records=MAX_RECORDS):
    """Validate records before any translation, embedding, or similarity work."""
    if not records:
        raise UploadValidationError(
            "Input channel is empty. Please feed records or upload documents."
        )
    validate_record_limit(records, source_label="Input dataset", max_records=max_records)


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
    """Execute translation, cleaning, deduplication, embeddings, similarity, and YAKE.

    Rejects datasets exceeding max_records before any expensive processing runs.
    """
    validate_records_for_analysis(records, max_records=max_records)

    def report(message):
        if progress_callback is not None:
            progress_callback(message)

    report("🔄 Translating and normalising input channels...")
    if batch_translate_fn is not None:
        translation_summary = batch_translate_fn(records)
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
    seen_pairs = set()

    for item, translated in translated_pairs:
        cleaned = clean_fn(translated)
        if len(cleaned) > 2:
            pair = (item, cleaned)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                cleaned_data.append(cleaned)
                original_data.append(item)

    if not cleaned_data:
        return {
            "embeddings": None,
            "similarity_matrix": None,
            "cleaned_data": [],
            "original_data": [],
            "keywords": {},
            "translation_summary": translation_summary,
        }

    report("🧼 Cleaning duplicate nodes...")
    report("🧠 Generating S-BERT neural embeddings (384-dimensional)...")
    embeddings = encode_fn(cleaned_data)

    report("📊 Computing cosine similarity matrices...")
    similarity_matrix = similarity_fn(embeddings)

    report("🔑 Extracting semantic keywords via YAKE...")
    item_keywords = {
        idx: keyword_fn(text)
        for idx, text in enumerate(cleaned_data)
    }

    return {
        "embeddings": embeddings,
        "similarity_matrix": similarity_matrix,
        "cleaned_data": cleaned_data,
        "original_data": original_data,
        "keywords": item_keywords,
        "translation_summary": translation_summary,
    }
