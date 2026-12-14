"""Safe, read-only CSV report builders preserving original records and references."""

import pandas as pd

from model_utils import DEFAULT_MODEL_NAME


def _resolve_record_number(index, record_indices=None):
    """Return 1-based original input line/row number for an analyzed record index."""
    if record_indices is not None and 0 <= index < len(record_indices):
        return int(record_indices[index]) + 1
    return int(index) + 1


def _build_group_lookup(groups):
    """Map record index -> 1-based duplicate group number."""
    group_by_node = {}
    for group_idx, group in enumerate(groups or [], start=1):
        for node_idx in group:
            group_by_node[int(node_idx)] = group_idx
    return group_by_node


def dataframe_to_csv_bytes(df):
    """Serialize a DataFrame cleanly as UTF-8-SIG CSV bytes for spreadsheet compatibility."""
    return df.to_csv(index=False).encode("utf-8-sig")


def build_csv_record_row_mapping(csv_dataset, record_indices):
    """Map each analyzed record index (0..N-1) to its complete original CsvRowRecord."""
    if csv_dataset is None:
        return {}
    return csv_dataset.map_analyzed_records(record_indices)


def build_preserved_csv_dataframe(csv_dataset, row_indices=None):
    """Return a fresh DataFrame containing preserved original CSV headers, rows, and cell values."""
    if csv_dataset is None:
        raise ValueError("csv_dataset must not be None.")
    return csv_dataset.to_dataframe(row_indices=row_indices)


def export_preserved_csv_bytes(csv_dataset, row_indices=None, encoding="utf-8-sig"):
    """Serialize preserved original CSV dataset bytes with intact quoting, delimiters, and Unicode."""
    if csv_dataset is None:
        raise ValueError("csv_dataset must not be None.")
    return csv_dataset.to_csv_bytes(row_indices=row_indices, encoding=encoding)


def build_duplicate_records_report(
    original_data,
    groups,
    detailed_pairs,
    raw_similarity_matrix,
    record_indices=None,
    source_name="Manual Text Input",
):
    """Build a DataFrame of confirmed duplicate pairs preserving original records."""
    group_by_node = _build_group_lookup(groups)
    rows = []
    for pair_idx, (i, j, hybrid_score) in enumerate(detailed_pairs or [], start=1):
        rec_a = original_data[i]
        rec_b = original_data[j]
        sem_score = float(raw_similarity_matrix[i][j])
        hyb_score = float(hybrid_score)
        if rec_a == rec_b:
            match_type = "Exact Duplicate"
        elif hyb_score >= 0.90:
            match_type = "High Strength"
        elif hyb_score >= 0.80:
            match_type = "Moderate Strength"
        else:
            match_type = "Confirmed Match"
        rows.append(
            {
                "Pair_Number": pair_idx,
                "Duplicate_Group": group_by_node.get(int(i), ""),
                "Status": "Confirmed Duplicate",
                "Match_Strength": match_type,
                "Record_A_Number": _resolve_record_number(i, record_indices),
                "Record_A_Text": rec_a,
                "Record_B_Number": _resolve_record_number(j, record_indices),
                "Record_B_Text": rec_b,
                "Hybrid_Score": round(hyb_score, 4),
                "Semantic_Score": round(sem_score, 4),
                "Source": source_name,
            }
        )
    columns = [
        "Pair_Number",
        "Duplicate_Group",
        "Status",
        "Match_Strength",
        "Record_A_Number",
        "Record_A_Text",
        "Record_B_Number",
        "Record_B_Text",
        "Hybrid_Score",
        "Semantic_Score",
        "Source",
    ]
    return pd.DataFrame(rows, columns=columns)


def build_potential_matches_report(
    original_data,
    candidate_review_pairs,
    threshold,
    record_indices=None,
    source_name="Manual Text Input",
):
    """Build a DataFrame of sub-threshold human-review candidates (never auto-grouped)."""
    rows = []
    thresh_val = round(float(threshold), 4)
    for cand_idx, item in enumerate(candidate_review_pairs or [], start=1):
        i = int(item["i"])
        j = int(item["j"])
        rows.append(
            {
                "Review_ID": cand_idx,
                "Status": "Potential Match - Human Review",
                "Auto_Grouped": "No",
                "Record_A_Number": _resolve_record_number(i, record_indices),
                "Record_A_Text": original_data[i],
                "Record_B_Number": _resolve_record_number(j, record_indices),
                "Record_B_Text": original_data[j],
                "Hybrid_Score": round(float(item["hybrid_score"]), 4),
                "Semantic_Score": round(float(item["semantic_score"]), 4),
                "Cutoff_Threshold": thresh_val,
                "Review_Reason": item.get("reason", ""),
                "Source": source_name,
            }
        )
    columns = [
        "Review_ID",
        "Status",
        "Auto_Grouped",
        "Record_A_Number",
        "Record_A_Text",
        "Record_B_Number",
        "Record_B_Text",
        "Hybrid_Score",
        "Semantic_Score",
        "Cutoff_Threshold",
        "Review_Reason",
        "Source",
    ]
    return pd.DataFrame(rows, columns=columns)


def build_critical_differences_report(
    original_data,
    blocked_review_pairs,
    pair_analyses=None,
    record_indices=None,
    source_name="Manual Text Input",
):
    """Build a DataFrame of high-similarity pairs blocked due to factual conflicts."""
    analyses = pair_analyses or {}
    rows = []
    for alert_idx, item in enumerate(blocked_review_pairs or [], start=1):
        i = int(item["i"])
        j = int(item["j"])
        analysis = item.get("analysis") or analyses.get((i, j), {})
        signals = analysis.get("detected_signals") or []
        conflict_summary = "; ".join(
            f"{sig.get('signal_type', 'difference') if isinstance(sig, dict) else getattr(sig, 'signal_type', 'difference')}: "
            f"{sig.get('detail_a', '') if isinstance(sig, dict) else getattr(sig, 'detail_a', '')} != "
            f"{sig.get('detail_b', '') if isinstance(sig, dict) else getattr(sig, 'detail_b', '')}"
            for sig in signals
        )
        risk_flags = " | ".join(str(flag) for flag in (analysis.get("risk_flags") or []))
        rows.append(
            {
                "Alert_ID": alert_idx,
                "Status": "Critical Difference - Blocked",
                "Auto_Grouped": "No",
                "Record_A_Number": _resolve_record_number(i, record_indices),
                "Record_A_Text": original_data[i],
                "Record_B_Number": _resolve_record_number(j, record_indices),
                "Record_B_Text": original_data[j],
                "Semantic_Score": round(float(item["semantic_score"]), 4),
                "Hybrid_Score": round(float(item["hybrid_score"]), 4),
                "Detected_Conflicts": conflict_summary,
                "Risk_Details": risk_flags,
                "Source": source_name,
            }
        )
    columns = [
        "Alert_ID",
        "Status",
        "Auto_Grouped",
        "Record_A_Number",
        "Record_A_Text",
        "Record_B_Number",
        "Record_B_Text",
        "Semantic_Score",
        "Hybrid_Score",
        "Detected_Conflicts",
        "Risk_Details",
        "Source",
    ]
    return pd.DataFrame(rows, columns=columns)


def build_analysis_summary_report(
    total_records,
    total_groups,
    total_matches,
    potential_matches_count,
    critical_differences_count,
    threshold,
    source_name="Manual Text Input",
    external_translation_enabled=False,
):
    """Build a concise read-only audit summary DataFrame of the analysis run."""
    rows = [
        {"Metric": "Input Source", "Value": str(source_name)},
        {"Metric": "Total Records Analyzed", "Value": str(int(total_records))},
        {"Metric": "Confirmed Duplicate Pairs", "Value": str(int(total_matches))},
        {"Metric": "Confirmed Duplicate Groups", "Value": str(int(total_groups))},
        {"Metric": "Potential Matches Requiring Review", "Value": str(int(potential_matches_count))},
        {"Metric": "Critical Differences Blocked", "Value": str(int(critical_differences_count))},
        {"Metric": "Similarity Cutoff Threshold", "Value": f"{float(threshold):.2f}"},
        {
            "Metric": "External Translation",
            "Value": "Enabled (opt-in)" if external_translation_enabled else "Disabled (local analysis only)",
        },
        {"Metric": "Embedding Model", "Value": DEFAULT_MODEL_NAME},
        {
            "Metric": "Data Integrity Policy",
            "Value": "Original records preserved verbatim; no records merged, edited, or deleted automatically.",
        },
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])
