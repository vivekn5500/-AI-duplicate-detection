"""Safe CSV cleaning, reconciliation exports, and read-only audit report builders."""

import csv
from dataclasses import dataclass
import io

import pandas as pd

from model_utils import DEFAULT_MODEL_NAME
from review_utils import (
    CRITICAL_DECISION_KEEP_A,
    CRITICAL_DECISION_KEEP_B,
    CRITICAL_DECISION_KEEP_BOTH,
    DISPOSITION_EXCLUDED,
    DISPOSITION_RETAINED,
    GROUP_ACTION_KEEP_ALL,
    GROUP_ACTION_KEEP_MULTIPLE,
    GROUP_ACTION_KEEP_ONE,
    GROUP_ACTION_NOT_DUPLICATES,
    POTENTIAL_DECISION_CONFIRM,
    POTENTIAL_DECISION_REJECT,
    compute_review_progress,
    get_confirmed_group_decision,
    get_critical_difference_decision,
    get_potential_match_decision,
    is_confirmed_group_resolved,
    is_critical_difference_resolved,
    is_potential_match_resolved,
    reconcile_csv_decisions,
    validate_reconciliation,
)
from upload_utils import sanitize_csv_cell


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


def dataframe_to_csv_bytes(df, sanitize_formulas=True):
    """Serialize a DataFrame as UTF-8-SIG CSV bytes with optional formula-injection protection.

    When sanitize_formulas=True (default), dangerous formula-like string cells
    are prefixed with a leading single quote ("'") on a fresh copy so spreadsheet
    applications do not evaluate them as formulas, without mutating `df`.
    """
    if not sanitize_formulas:
        return df.to_csv(index=False).encode("utf-8-sig")

    safe_columns = [sanitize_csv_cell(col) if isinstance(col, str) else col for col in df.columns]
    col_data = {}
    for col_idx in range(df.shape[1]):
        series = df.iloc[:, col_idx]
        if pd.api.types.is_numeric_dtype(series.dtype):
            col_data[col_idx] = series.tolist()
        else:
            col_data[col_idx] = [
                sanitize_csv_cell(val) if isinstance(val, str) else val
                for val in series.tolist()
            ]
    safe_df = pd.DataFrame(col_data)
    safe_df.columns = safe_columns
    return safe_df.to_csv(index=False).encode("utf-8-sig")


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


def export_preserved_csv_bytes(
    csv_dataset,
    row_indices=None,
    encoding="utf-8-sig",
    sanitize_formulas=True,
):
    """Serialize preserved original CSV dataset bytes with intact quoting, delimiters, and Unicode.

    When sanitize_formulas=True (default), formula-like values are prefixed with
    a leading apostrophe in exported CSV bytes without modifying `csv_dataset`.
    """
    if csv_dataset is None:
        raise ValueError("csv_dataset must not be None.")
    return csv_dataset.to_csv_bytes(
        row_indices=row_indices,
        encoding=encoding,
        sanitize_formulas=sanitize_formulas,
    )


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
    reconciliation=None,
    progress=None,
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
    if reconciliation is not None:
        rows.extend(
            [
                {"Metric": "Original CSV Records", "Value": str(int(reconciliation.original_count))},
                {"Metric": "Retained Records", "Value": str(int(reconciliation.retained_count))},
                {"Metric": "Excluded Records", "Value": str(int(reconciliation.excluded_count))},
                {
                    "Metric": "Unresolved Review Decisions",
                    "Value": str(int(reconciliation.unresolved_decisions_count)),
                },
                {
                    "Metric": "Reconciliation Status",
                    "Value": "Verified (Original = Retained + Excluded)" if reconciliation.is_valid else "Failed",
                },
            ]
        )
    if progress is not None:
        rows.extend(
            [
                {
                    "Metric": "Duplicate Groups Resolved",
                    "Value": f"{progress.resolved_groups} / {progress.total_groups}",
                },
                {
                    "Metric": "Review Items Resolved",
                    "Value": f"{progress.resolved_review_items} / {progress.total_review_items}",
                },
            ]
        )
    return pd.DataFrame(rows, columns=["Metric", "Value"])


@dataclass(frozen=True)
class CsvExportBundle:
    """Validated bundle containing reconciliation state and all 8 CSV export payloads."""

    reconciliation: object
    progress: object
    cleaned_csv_bytes: bytes
    excluded_csv_bytes: bytes
    confirmed_groups_df: pd.DataFrame
    confirmed_groups_bytes: bytes
    unique_records_df: pd.DataFrame
    unique_records_bytes: bytes
    potential_matches_df: pd.DataFrame
    potential_matches_bytes: bytes
    critical_differences_df: pd.DataFrame
    critical_differences_bytes: bytes
    audit_df: pd.DataFrame
    audit_bytes: bytes
    summary_df: pd.DataFrame
    summary_bytes: bytes
    cleaned_preview_df: pd.DataFrame
    excluded_preview_df: pd.DataFrame


def _make_unique_display_columns(columns):
    """Ensure strictly unique column names for pandas/PyArrow DataFrame display without mutating CSV headers."""
    used = set()
    unique_cols = []
    for col in columns:
        base = str(col) if str(col) != "" else "Unnamed_Column"
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base} ({suffix})"
            suffix += 1
        used.add(candidate)
        unique_cols.append(candidate)
    return unique_cols


def _serialize_rows_to_csv_bytes(
    headers,
    rows,
    delimiter=",",
    encoding="utf-8-sig",
    sanitize_formulas=True,
):
    """Write headers and cell rows cleanly using RFC-4180 quoting and optional formula safety."""
    buf = io.StringIO(newline="")
    writer = csv.writer(
        buf,
        delimiter=delimiter,
        quotechar='"',
        doublequote=True,
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\n",
    )
    if sanitize_formulas:
        writer.writerow([sanitize_csv_cell(col) for col in headers])
        for row in rows:
            writer.writerow([sanitize_csv_cell(cell) for cell in row])
    else:
        writer.writerow(list(headers))
        for row in rows:
            writer.writerow(list(row))
    return buf.getvalue().encode(encoding)


def build_cleaned_csv_dataframe(csv_dataset, reconciliation):
    """Build a fresh DataFrame of retained original CSV rows in original row order."""
    validate_reconciliation(reconciliation, csv_dataset)
    return csv_dataset.to_dataframe(row_indices=reconciliation.retained_row_indices)


def export_cleaned_csv_bytes(
    csv_dataset,
    reconciliation,
    encoding="utf-8-sig",
    sanitize_formulas=True,
):
    """Serialize the cleaned CSV dataset preserving headers, cells, row order, and spreadsheet safety."""
    validate_reconciliation(reconciliation, csv_dataset)
    return export_preserved_csv_bytes(
        csv_dataset,
        row_indices=reconciliation.retained_row_indices,
        encoding=encoding,
        sanitize_formulas=sanitize_formulas,
    )


def _excluded_record_rows_data(csv_dataset, reconciliation):
    validate_reconciliation(reconciliation, csv_dataset)
    disp_by_row = {d.row_index: d for d in reconciliation.dispositions}
    prefix_headers = [
        "Original_Record_Number",
        "Exclusion_Reason",
        "Decision_Type",
        "Retained_Record_References",
    ]
    data_rows = []
    for r_idx in reconciliation.excluded_row_indices:
        disp = disp_by_row[r_idx]
        orig_row = csv_dataset.row_for_row_index(r_idx)
        data_rows.append(
            [
                str(disp.record_number),
                disp.reason,
                disp.decision_type,
                disp.retained_record_refs,
            ]
            + list(orig_row.cells)
        )
    return prefix_headers + list(csv_dataset.headers), data_rows


def build_excluded_records_dataframe(csv_dataset, reconciliation):
    """Build a DataFrame of excluded records with reasons, references, and all original columns."""
    full_headers, data_rows = _excluded_record_rows_data(csv_dataset, reconciliation)
    return pd.DataFrame(data_rows, columns=_make_unique_display_columns(full_headers))


def export_excluded_records_csv_bytes(
    csv_dataset,
    reconciliation,
    encoding="utf-8-sig",
    sanitize_formulas=True,
):
    """Serialize excluded original records with audit columns, original columns, and formula protection."""
    full_headers, data_rows = _excluded_record_rows_data(csv_dataset, reconciliation)
    return _serialize_rows_to_csv_bytes(
        full_headers,
        data_rows,
        delimiter=",",
        encoding=encoding,
        sanitize_formulas=sanitize_formulas,
    )


def _unique_record_rows_data(csv_dataset, review_plan, reconciliation):
    validate_reconciliation(reconciliation, csv_dataset)
    disp_by_row = {d.row_index: d for d in reconciliation.dispositions}
    unanalyzed_set = set(review_plan.unanalyzed_row_indices)
    prefix_headers = [
        "Original_Record_Number",
        "Category",
        "Final_Disposition",
        "Retention_Reason",
    ]
    data_rows = []
    for r_idx in review_plan.unique_row_indices:
        disp = disp_by_row[r_idx]
        orig_row = csv_dataset.row_for_row_index(r_idx)
        category = (
            "Unanalyzed Original Row"
            if r_idx in unanalyzed_set
            else "Unique Analyzed Record"
        )
        data_rows.append(
            [
                str(disp.record_number),
                category,
                disp.disposition,
                disp.reason,
            ]
            + list(orig_row.cells)
        )
    return prefix_headers + list(csv_dataset.headers), data_rows


def build_unique_records_report(csv_dataset, review_plan, reconciliation):
    """Build a DataFrame of unique records (retained by default) with all original columns."""
    full_headers, data_rows = _unique_record_rows_data(csv_dataset, review_plan, reconciliation)
    return pd.DataFrame(data_rows, columns=_make_unique_display_columns(full_headers))


def export_unique_records_csv_bytes(
    csv_dataset,
    review_plan,
    reconciliation,
    encoding="utf-8-sig",
    sanitize_formulas=True,
):
    """Serialize unique records report bytes preserving headers, cells, and spreadsheet formula safety."""
    full_headers, data_rows = _unique_record_rows_data(csv_dataset, review_plan, reconciliation)
    return _serialize_rows_to_csv_bytes(
        full_headers,
        data_rows,
        delimiter=",",
        encoding=encoding,
        sanitize_formulas=sanitize_formulas,
    )


def build_confirmed_groups_report(
    csv_dataset,
    review_plan,
    decisions_state,
    reconciliation=None,
    source_name="Uploaded CSV",
):
    """Build a group-level report of confirmed duplicate groups, scores, and user decisions."""
    row_number_by_idx = {row.row_index: row.record_number for row in csv_dataset.rows}
    disp_by_row = (
        {d.row_index: d for d in reconciliation.dispositions}
        if reconciliation is not None
        else None
    )
    action_display = {
        GROUP_ACTION_KEEP_ONE: "Keep one selected record",
        GROUP_ACTION_KEEP_MULTIPLE: "Keep multiple selected records",
        GROUP_ACTION_KEEP_ALL: "Keep all records",
        GROUP_ACTION_NOT_DUPLICATES: "Marked as not duplicates",
    }

    rows = []
    for grp in review_plan.confirmed_groups:
        dec = get_confirmed_group_decision(decisions_state, grp.row_indices)
        resolved = is_confirmed_group_resolved(dec)
        act = dec["action"]

        if disp_by_row is not None:
            retained_nums = [
                row_number_by_idx[idx]
                for idx in grp.row_indices
                if disp_by_row[idx].disposition == DISPOSITION_RETAINED
            ]
            excluded_nums = [
                row_number_by_idx[idx]
                for idx in grp.row_indices
                if disp_by_row[idx].disposition == DISPOSITION_EXCLUDED
            ]
        else:
            kept_set = set(dec["kept_row_indices"]) if resolved else set(grp.row_indices)
            retained_nums = [row_number_by_idx[idx] for idx in grp.row_indices if idx in kept_set]
            excluded_nums = [row_number_by_idx[idx] for idx in grp.row_indices if idx not in kept_set]

        pair_notes = "; ".join(
            f"Record #{pd_item.record_number_a} vs #{pd_item.record_number_b}: "
            f"Hybrid={pd_item.hybrid_score:.4f}, Semantic={pd_item.semantic_score:.4f} ({pd_item.explanation})"
            for pd_item in grp.pair_details
        )
        first_col_texts = " | ".join(
            f"#{row.record_number}: {row.cells[0] if row.cells else ''}"
            for row in grp.rows
        )
        rows.append(
            {
                "Group_Number": grp.group_number,
                "Record_Numbers": ", ".join(str(row.record_number) for row in grp.rows),
                "Record_Count": len(grp.rows),
                "Decision_Status": "Resolved" if resolved else "Unresolved (Retained by Default)",
                "Decision_Action": action_display.get(act, "Not decided yet (all retained)")
                if resolved
                else "Not decided yet (all retained)",
                "Retained_Record_Numbers": ", ".join(str(n) for n in retained_nums),
                "Excluded_Record_Numbers": ", ".join(str(n) for n in excluded_nums),
                "Min_Hybrid_Score": round(grp.min_hybrid_score, 4),
                "Max_Hybrid_Score": round(grp.max_hybrid_score, 4),
                "Min_Semantic_Score": round(grp.min_semantic_score, 4),
                "Max_Semantic_Score": round(grp.max_semantic_score, 4),
                "Pairwise_Scores_And_Explanations": pair_notes,
                "First_Column_Texts": first_col_texts,
                "Source": source_name,
            }
        )

    columns = [
        "Group_Number",
        "Record_Numbers",
        "Record_Count",
        "Decision_Status",
        "Decision_Action",
        "Retained_Record_Numbers",
        "Excluded_Record_Numbers",
        "Min_Hybrid_Score",
        "Max_Hybrid_Score",
        "Min_Semantic_Score",
        "Max_Semantic_Score",
        "Pairwise_Scores_And_Explanations",
        "First_Column_Texts",
        "Source",
    ]
    return pd.DataFrame(rows, columns=columns)


def build_csv_potential_matches_report(
    review_plan,
    decisions_state,
    threshold,
    source_name="Uploaded CSV",
):
    """Build a DataFrame of borderline potential matches including user review decisions."""
    rows = []
    thresh_val = round(float(threshold), 4)
    for item in review_plan.potential_matches:
        dec = get_potential_match_decision(decisions_state, item.row_index_a, item.row_index_b)
        d_val = dec["decision"]
        kept = dec["kept_row_indices"]
        if d_val == POTENTIAL_DECISION_CONFIRM:
            user_decision = "Confirmed as Duplicates"
            if len(kept) == 1:
                kept_nums = str(item.row_a.record_number if kept[0] == item.row_index_a else item.row_b.record_number)
            else:
                kept_nums = f"{item.row_a.record_number}, {item.row_b.record_number}"
        elif d_val == POTENTIAL_DECISION_REJECT:
            user_decision = "Rejected (Not Duplicates)"
            kept_nums = f"{item.row_a.record_number}, {item.row_b.record_number}"
        else:
            user_decision = "Left for Later (Unresolved)"
            kept_nums = f"{item.row_a.record_number}, {item.row_b.record_number}"

        rows.append(
            {
                "Review_ID": item.review_number,
                "Status": "Potential Match - Human Review",
                "Auto_Grouped": "No",
                "User_Decision": user_decision,
                "Retained_Record_Numbers": kept_nums,
                "Record_A_Number": item.row_a.record_number,
                "Record_A_Text": item.row_a.cells[0] if item.row_a.cells else "",
                "Record_B_Number": item.row_b.record_number,
                "Record_B_Text": item.row_b.cells[0] if item.row_b.cells else "",
                "Hybrid_Score": round(item.hybrid_score, 4),
                "Semantic_Score": round(item.semantic_score, 4),
                "Cutoff_Threshold": thresh_val,
                "Review_Reason": item.reason,
                "Source": source_name,
            }
        )

    columns = [
        "Review_ID",
        "Status",
        "Auto_Grouped",
        "User_Decision",
        "Retained_Record_Numbers",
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


def build_csv_critical_differences_report(
    review_plan,
    decisions_state,
    source_name="Uploaded CSV",
):
    """Build a DataFrame of critical differences including explicit user decisions."""
    rows = []
    for item in review_plan.critical_differences:
        dec = get_critical_difference_decision(decisions_state, item.row_index_a, item.row_index_b)
        d_val = dec["decision"]
        if d_val == CRITICAL_DECISION_KEEP_BOTH:
            user_decision = "Keep Both Records Separate"
            kept_nums = f"{item.row_a.record_number}, {item.row_b.record_number}"
        elif d_val == CRITICAL_DECISION_KEEP_A:
            user_decision = f"Treat as Duplicates (Keep Record #{item.row_a.record_number})"
            kept_nums = str(item.row_a.record_number)
        elif d_val == CRITICAL_DECISION_KEEP_B:
            user_decision = f"Treat as Duplicates (Keep Record #{item.row_b.record_number})"
            kept_nums = str(item.row_b.record_number)
        else:
            user_decision = "Unresolved (Both Retained Separately)"
            kept_nums = f"{item.row_a.record_number}, {item.row_b.record_number}"

        conflict_summary = "; ".join(
            f"{sig.get('signal_type', 'difference')}: "
            f"{sig.get('detail_a', '')} != {sig.get('detail_b', '')}"
            for sig in item.detected_signals
        )
        risk_flags = " | ".join(item.risk_flags)

        rows.append(
            {
                "Alert_ID": item.alert_number,
                "Status": "Critical Difference - Blocked",
                "Auto_Grouped": "No",
                "User_Decision": user_decision,
                "Retained_Record_Numbers": kept_nums,
                "Record_A_Number": item.row_a.record_number,
                "Record_A_Text": item.row_a.cells[0] if item.row_a.cells else "",
                "Record_B_Number": item.row_b.record_number,
                "Record_B_Text": item.row_b.cells[0] if item.row_b.cells else "",
                "Semantic_Score": round(item.semantic_score, 4),
                "Hybrid_Score": round(item.hybrid_score, 4),
                "Detected_Conflicts": conflict_summary,
                "Risk_Details": risk_flags,
                "Source": source_name,
            }
        )

    columns = [
        "Alert_ID",
        "Status",
        "Auto_Grouped",
        "User_Decision",
        "Retained_Record_Numbers",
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


def build_review_decision_audit_report(csv_dataset, reconciliation, source_name="Uploaded CSV"):
    """Build a record-level disposition audit DataFrame covering every original CSV row once."""
    validate_reconciliation(reconciliation, csv_dataset)
    rows = []
    for disp in reconciliation.dispositions:
        orig_row = csv_dataset.row_for_row_index(disp.row_index)
        rows.append(
            {
                "Original_Record_Number": disp.record_number,
                "Final_Disposition": disp.disposition,
                "Review_Category": disp.review_category,
                "Decision_Status": disp.decision_status,
                "Decision_Type": disp.decision_type,
                "Disposition_Reason": disp.reason,
                "Retained_Record_References": disp.retained_record_refs,
                "Group_Or_Pair_Reference": disp.group_or_pair_ref,
                "First_Column_Text": orig_row.cells[0] if orig_row.cells else "",
                "Source": source_name,
            }
        )

    columns = [
        "Original_Record_Number",
        "Final_Disposition",
        "Review_Category",
        "Decision_Status",
        "Decision_Type",
        "Disposition_Reason",
        "Retained_Record_References",
        "Group_Or_Pair_Reference",
        "First_Column_Text",
        "Source",
    ]
    return pd.DataFrame(rows, columns=columns)


def generate_validated_csv_export_bundle(
    csv_dataset,
    review_plan,
    decisions_state,
    total_matches,
    threshold,
    source_name="Uploaded CSV",
    external_translation_enabled=False,
    reconciliation_fn=None,
):
    """Reconcile decisions, validate all invariants, and generate all 8 verified CSV exports."""
    if reconciliation_fn is None:
        reconciliation_fn = reconcile_csv_decisions
    progress = compute_review_progress(review_plan, decisions_state)
    reconciliation = reconciliation_fn(csv_dataset, review_plan, decisions_state)
    validate_reconciliation(reconciliation, csv_dataset)

    cleaned_csv_bytes = export_cleaned_csv_bytes(csv_dataset, reconciliation)
    excluded_csv_bytes = export_excluded_records_csv_bytes(csv_dataset, reconciliation)

    cleaned_preview_df = build_cleaned_csv_dataframe(csv_dataset, reconciliation)
    cleaned_preview_df.columns = _make_unique_display_columns(cleaned_preview_df.columns)
    excluded_preview_df = build_excluded_records_dataframe(csv_dataset, reconciliation)

    confirmed_groups_df = build_confirmed_groups_report(
        csv_dataset,
        review_plan,
        decisions_state,
        reconciliation=reconciliation,
        source_name=source_name,
    )
    unique_records_df = build_unique_records_report(
        csv_dataset,
        review_plan,
        reconciliation,
    )
    potential_matches_df = build_csv_potential_matches_report(
        review_plan,
        decisions_state,
        threshold=threshold,
        source_name=source_name,
    )
    critical_differences_df = build_csv_critical_differences_report(
        review_plan,
        decisions_state,
        source_name=source_name,
    )
    audit_df = build_review_decision_audit_report(
        csv_dataset,
        reconciliation,
        source_name=source_name,
    )
    summary_df = build_analysis_summary_report(
        total_records=csv_dataset.total_rows,
        total_groups=len(review_plan.confirmed_groups),
        total_matches=total_matches,
        potential_matches_count=len(review_plan.potential_matches),
        critical_differences_count=len(review_plan.critical_differences),
        threshold=threshold,
        source_name=source_name,
        external_translation_enabled=external_translation_enabled,
        reconciliation=reconciliation,
        progress=progress,
    )

    confirmed_groups_bytes = dataframe_to_csv_bytes(confirmed_groups_df)
    unique_records_bytes = export_unique_records_csv_bytes(
        csv_dataset,
        review_plan,
        reconciliation,
    )
    potential_matches_bytes = dataframe_to_csv_bytes(potential_matches_df)
    critical_differences_bytes = dataframe_to_csv_bytes(critical_differences_df)
    audit_bytes = dataframe_to_csv_bytes(audit_df)
    summary_bytes = dataframe_to_csv_bytes(summary_df)

    # Validate every generated CSV payload has content and exact row counts
    all_payloads = (
        cleaned_csv_bytes,
        excluded_csv_bytes,
        confirmed_groups_bytes,
        unique_records_bytes,
        potential_matches_bytes,
        critical_differences_bytes,
        audit_bytes,
        summary_bytes,
    )
    if any(not payload for payload in all_payloads):
        raise ValueError("One or more generated CSV export payloads were empty.")
    if len(cleaned_preview_df) != reconciliation.retained_count:
        raise ValueError("Cleaned CSV row count does not match retained reconciliation count.")
    if len(excluded_preview_df) != reconciliation.excluded_count:
        raise ValueError("Excluded CSV row count does not match excluded reconciliation count.")
    if len(audit_df) != reconciliation.original_count:
        raise ValueError("Audit report row count does not match original CSV record count.")

    return CsvExportBundle(
        reconciliation=reconciliation,
        progress=progress,
        cleaned_csv_bytes=cleaned_csv_bytes,
        excluded_csv_bytes=excluded_csv_bytes,
        confirmed_groups_df=confirmed_groups_df,
        confirmed_groups_bytes=confirmed_groups_bytes,
        unique_records_df=unique_records_df,
        unique_records_bytes=unique_records_bytes,
        potential_matches_df=potential_matches_df,
        potential_matches_bytes=potential_matches_bytes,
        critical_differences_df=critical_differences_df,
        critical_differences_bytes=critical_differences_bytes,
        audit_df=audit_df,
        audit_bytes=audit_bytes,
        summary_df=summary_df,
        summary_bytes=summary_bytes,
        cleaned_preview_df=cleaned_preview_df,
        excluded_preview_df=excluded_preview_df,
    )
