"""Analysis pipeline entry point with defensive record-limit validation."""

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
):
    """Execute translation, cleaning, deduplication, embeddings, similarity, and YAKE.

    Rejects datasets exceeding max_records before any expensive processing runs.
    """
    validate_records_for_analysis(records, max_records=max_records)

    def report(message):
        if progress_callback is not None:
            progress_callback(message)

    report("🔄 Translating and normalising input channels...")
    cleaned_data = []
    original_data = []
    seen_pairs = set()

    for item in records:
        translated = translate_fn(item)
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
    }
